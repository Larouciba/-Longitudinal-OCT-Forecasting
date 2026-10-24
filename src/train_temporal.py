"""
时序模型训练 —— UNetTemporal (LSTM历史 + FiLM) + PatchGAN。
val 直接算 SSIM, 按最高 SSIM 保存 best.pth (因为目标是提高 SSIM)。

用法:
    python train_temporal.py --out ../runs/temporal_a3 \
        --data_root .../OLIVES --csv .../Clinical_Data_Images.xlsx \
        --history_len 3 --epochs 120 --batch 6 --lambda_gan 0.005
"""
import argparse, os, random, sys
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from skimage.metrics import structural_similarity
from tqdm import tqdm

from datasets.olives_seq import (build_sequence_index, OLIVESSequenceDataset)
from datasets.olives_pairs import train_val_split
from models.unet_temporal import UNetTemporal
from models.unet_concat import UNetConcat
from models.unet_concat_aux import UNetConcatAux
from models.discriminator import PatchDiscriminator
from losses import ReconLoss, PerceptualLoss, _gaussian_kernel

TEN_SLICES = [15, 17, 19, 21, 23, 25, 27, 29, 31, 33]
# arm1 = [Δ, Monthly, TREX, GILA]        —— 只给治疗方案 (消融 A1)
# arm  = [Δ, Monthly, TREX, GILA, BCVA, CST] —— 再加临床基线 (消融 A3)
COND_DIM   = {'a0': 0, 'a1': 1, 'a2': 3, 'a3': 5, 'arm1': 4, 'arm': 6}


def run_G(G, hist, cond, arch, mode):
    """统一前向。带辅助头的模型返回 (img, clin); 这里只返回影像, 辅助输出另取。"""
    out = _fwd(G, hist, cond, arch, mode)
    return out[0] if isinstance(out, tuple) else out


def _fwd(G, hist, cond, arch, mode):
    if arch == 'concat':
        B, k, C, H, W = hist.shape
        x = hist.reshape(B, k * C, H, W)
        return G(x) if mode == 'a0' else G(x, cond)
    return G(hist) if mode == 'a0' else G(hist, cond)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode',        default='a3',
                   choices=['a0', 'a1', 'a2', 'a3', 'arm1', 'arm'],
                   help="arm = TREX-DME 内部随机分组(Monthly/TREX/GILA)作为治疗条件 —— 同药同病, 干净")
    p.add_argument('--arch',        default='lstm', choices=['lstm', 'concat'])
    p.add_argument('--data_root',   required=True)
    p.add_argument('--csv',         required=True)
    p.add_argument('--out',         required=True)
    p.add_argument('--history_len', type=int,   default=3)
    p.add_argument('--slices',      type=str,   default=None,
                   help='逗号分隔的切片索引, 如 "14,15,...,33"。默认用 TEN_SLICES(10张)。'
                        '用来测试"更多切片能不能提高 SSIM"。')
    p.add_argument('--stratify_arm', action='store_true',
                   help='按随机分组分层抽验证眼 —— 三臂比较必须开, 否则某一组可能只剩 1 只眼')
    p.add_argument('--horizon',     type=int,   default=1,
                   help='预测多远。1=下一次随访(默认)。治疗效应是【累积】的: '
                        'h=1 时三组真实 CST 中位只差 4µm(远低于可分辨), h=8 时差 34µm。')
    p.add_argument('--img_size',    type=int,   default=256)
    p.add_argument('--batch',       type=int,   default=6)
    p.add_argument('--epochs',      type=int,   default=120)
    p.add_argument('--lr',          type=float, default=2e-4)
    p.add_argument('--workers',     type=int,   default=4)
    p.add_argument('--lambda_gan',  type=float, default=0.005)
    p.add_argument('--lambda_perc', type=float, default=0.005)
    p.add_argument('--alpha',       type=float, default=0.5,
                   help='SSIM 权重: recon = L1 + alpha*SSIMLoss。大 alpha = SSIM 主导')
    p.add_argument('--blur_sigma',  type=float, default=0.0,
                   help='>0 时 SSIM 项在去噪域计算(直接优化去噪域SSIM指标)')
    p.add_argument('--base_ch',     type=int,   default=64,
                   help='U-Net 基础通道数, 加大=更多容量 (默认64)')
    p.add_argument('--select_by',   default='raw', choices=['raw', 'denoised'],
                   help='按哪个指标选 best checkpoint')
    p.add_argument('--augment',     action='store_true')
    p.add_argument('--cohort',      default='all', choices=['all', 'prime', 'trex'],
                   help='prime = 只用 PRN 队列(周数真实、无共线混杂)')
    p.add_argument('--lambda_aux',  type=float, default=0.0,
                   help='>0 时启用辅助临床监督头(同时预测未来 BCVA/CST)')
    p.add_argument('--shuffle_cond', action='store_true',
                   help='负对照(旧): 训练时把 batch 内的条件随机打乱(每-batch临时)。'
                        '推荐改用固定置换。')
    p.add_argument('--shuffle_cond_fixed', action='store_true',
                   help='负对照: 对训练样本做固定逐行条件置换。')
    p.add_argument('--shuffle_cond_patient_fixed', action='store_true',
                   help='患者块负对照: 每位患者固定映射到另一患者的条件轨迹。')
    # ── 患者级划分 + 可复现种子 (投稿级严谨性) ──
    p.add_argument('--split', default='eye', choices=['eye', 'patient'],
                   help='patient = 按 Patient_ID 分折, 防患者泄漏 (默认 eye 保持旧行为)')
    p.add_argument('--fold',       type=int, default=0,   help='患者级第几折作验证')
    p.add_argument('--n_folds',    type=int, default=3,   help='患者级折数')
    p.add_argument('--split_seed', type=int, default=42,  help='患者洗牌种子(固定划分)')
    p.add_argument('--seed',       type=int, default=0,   help='模型初始化/训练随机种子')
    p.add_argument('--resume', action='store_true',
                   help='若 out/last_checkpoint.pth 存在, 恢复模型/优化器/调度器/RNG 后续训')
    return p.parse_args()


def set_seed(s):
    import random as _r
    _r.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def atomic_torch_save(value, path):
    """Write a checkpoint atomically so an interruption keeps the previous file valid."""
    tmp = path + '.tmp'
    torch.save(value, tmp)
    os.replace(tmp, path)


def make_blur(sigma, device):
    """GPU 高斯模糊(批量),用于去噪域评估 —— 比 scipy 逐样本快得多。"""
    k = int(2 * round(3 * sigma) + 1)
    kern = _gaussian_kernel(k, sigma, channels=1).to(device)
    pad = k // 2
    def blur(x):
        return torch.nn.functional.conv2d(x, kern, padding=pad, groups=1)
    return blur


@torch.no_grad()
def evaluate(G, loader, device, mode, arch, blur=None):
    """返回 (val_l1, val_ssim_raw, val_ssim_denoised)。"""
    G.eval()
    l1_sum, raw_sum, den_sum, n = 0.0, 0.0, 0.0, 0
    for batch in tqdm(loader, leave=False, desc='val'):
        if mode == 'a0':
            hist, tgt = batch[0], batch[1]; cond = None
        else:
            hist, tgt, cond = batch[0], batch[1], batch[2].to(device)
        hist, tgt = hist.to(device), tgt.to(device)
        pred = run_G(G, hist, cond, arch, mode)
        l1_sum += torch.nn.functional.l1_loss(pred, tgt).item() * len(tgt)

        pb, gb = blur(pred), blur(tgt)          # GPU 批量模糊
        pn, gn = pred.cpu().numpy(), tgt.cpu().numpy()
        pbn, gbn = pb.cpu().numpy(), gb.cpu().numpy()
        for b in range(len(tgt)):
            raw_sum += structural_similarity(pn[b, 0], gn[b, 0], data_range=1.0)
            den_sum += structural_similarity(pbn[b, 0], gbn[b, 0], data_range=1.0)
        n += len(tgt)
    return l1_sum / n, raw_sum / n, den_sum / n


def main():
    args   = parse_args()
    shuffle_modes = [
        args.shuffle_cond,
        args.shuffle_cond_fixed,
        args.shuffle_cond_patient_fixed,
    ]
    if sum(bool(value) for value in shuffle_modes) > 1:
        raise ValueError("condition-shuffle modes are mutually exclusive")
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)
    slices = [int(x) for x in args.slices.split(',')] if args.slices else TEN_SLICES
    print(f"Device: {device}  mode={args.mode}  history_len={args.history_len}  "
          f"horizon={args.horizon}  slices={len(slices)} ({slices[0]}..{slices[-1]})")

    seq_df = build_sequence_index(args.csv, scan_indices=slices,
                                  history_len=args.history_len, horizon=args.horizon)
    if args.cohort == 'prime':
        seq_df = seq_df[seq_df['cohort'] == 'Prime_FULL'].reset_index(drop=True)
        print(f"[cohort=prime] 只用 PRN 队列 —— Δweek 是真实周数, 无共线混杂")
    elif args.cohort == 'trex':
        seq_df = seq_df[seq_df['cohort'] == 'TREX DME'].reset_index(drop=True)
    if args.mode in ('arm', 'arm1'):
        seq_df = seq_df[seq_df['cohort'] == 'TREX DME'].reset_index(drop=True)
        n = seq_df.groupby('arm').size().to_dict()
        print(f"[mode=arm] 只用 TREX-DME 试验 —— 随机分组: {n}")
        print("           同药(雷珠单抗) 同病(DME), 唯一差异 = 打针策略 → 干净的治疗反事实")
    if args.split == 'patient':
        from datasets.olives_pairs import patient_fold_split
        train_df, val_df = patient_fold_split(
            seq_df, n_folds=args.n_folds, fold=args.fold, seed=args.split_seed)
        n_pv = val_df['patient_id'].nunique()
        print(f"[split=patient] fold {args.fold}/{args.n_folds} split_seed={args.split_seed}"
              f"  验证患者={n_pv}  (患者级, 无泄漏)")
    else:
        train_df, val_df = train_val_split(
            seq_df, stratify='arm' if args.stratify_arm else None)
    print(f"Sequence samples  train={len(train_df)}  val={len(val_df)}  "
          f"(需≥{args.history_len+1}次连续随访)  seed={args.seed}")

    use_aux = args.lambda_aux > 0
    # 负对照只改变训练集条件；所有验证模型仍用相同的真实条件评测。
    tr_shuf_seed = (10000 + args.split_seed) if args.shuffle_cond_fixed else None
    tr_patient_shuf_seed = (
        20000 + args.split_seed
        if args.shuffle_cond_patient_fixed
        else None
    )
    train_ds = OLIVESSequenceDataset(train_df, args.data_root, mode=args.mode,
                                     img_size=args.img_size, augment=args.augment,
                                     return_clinical=use_aux,
                                     shuffle_cond_seed=tr_shuf_seed,
                                     shuffle_cond_patient_seed=tr_patient_shuf_seed)
    val_ds   = OLIVESSequenceDataset(val_df,   args.data_root, mode=args.mode,
                                     img_size=args.img_size, augment=False,
                                     return_clinical=use_aux)
    if train_ds.shuffle_summary is not None:
        summary = train_ds.shuffle_summary
        print(
            f"[negative control] {summary['scheme']} seed={summary['seed']} "
            f"rows={summary['n_rows']}"
        )
        if 'n_patients' in summary:
            print(
                f"  patients={summary['n_patients']} "
                f"fixed_matches={summary['fixed_patient_matches']} "
                f"same_cohort_donors={summary['same_cohort_donor_fraction']:.3f}"
            )
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False,
                          num_workers=args.workers, pin_memory=True)

    cd = COND_DIM[args.mode]
    if use_aux:
        assert args.arch == 'concat', '辅助头目前只支持 concat'
        G = UNetConcatAux(k=args.history_len, out_ch=1, base_ch=args.base_ch, cond_dim=cd).to(device)
    elif args.arch == 'concat':
        G = UNetConcat(k=args.history_len, out_ch=1, base_ch=args.base_ch, cond_dim=cd).to(device)
    else:
        G = UNetTemporal(in_ch=1, out_ch=1, base_ch=args.base_ch, cond_dim=cd).to(device)

    use_gan = args.lambda_gan > 0
    recon_fn = ReconLoss(alpha=args.alpha, blur_sigma=args.blur_sigma).to(device)
    perc_fn  = PerceptualLoss().to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=1e-6)
    if use_gan:
        D = PatchDiscriminator(in_ch=2, base_ch=64).to(device)
        adv_fn = nn.BCEWithLogitsLoss()
        opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
        sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=1e-6)

    eval_blur = make_blur(1.5, device)     # 去噪域评估用(固定 sigma=1.5)

    n_g = sum(p.numel() for p in G.parameters() if p.requires_grad)
    print(f"arch={args.arch}  GAN={'on' if use_gan else 'off (pure regression)'}  "
          f"alpha={args.alpha}  blur_sigma={args.blur_sigma}  "
          f"select_by={args.select_by}  G params: {n_g:,}")

    best_ssim = -1.0
    start_epoch = 1
    last_checkpoint = os.path.join(args.out, 'last_checkpoint.pth')
    if args.resume and os.path.exists(last_checkpoint):
        state = torch.load(last_checkpoint, map_location=device, weights_only=False)
        G.load_state_dict(state['model'])
        opt_g.load_state_dict(state['optimizer_g'])
        sch_g.load_state_dict(state['scheduler_g'])
        best_ssim = float(state['best_ssim'])
        start_epoch = int(state['epoch']) + 1
        if use_gan:
            D.load_state_dict(state['discriminator'])
            opt_d.load_state_dict(state['optimizer_d'])
            sch_d.load_state_dict(state['scheduler_d'])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if torch.cuda.is_available() and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(
                [rng_state.cpu() for rng_state in state['cuda_rng']]
            )
        print(f"Resumed {last_checkpoint} at epoch {state['epoch']} "
              f"(next={start_epoch}, best={best_ssim:.4f})", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        G.train()
        g_sum = d_sum = 0.0
        for batch in tqdm(train_dl, leave=False, desc=f'ep{epoch}'):
            if args.mode == 'a0':
                hist, tgt = batch[0], batch[1]; cond = None
            else:
                hist, tgt, cond = batch[0], batch[1], batch[2].to(device)
                if args.shuffle_cond and cond.size(0) > 1:
                    cond = cond[torch.randperm(cond.size(0), device=device)]
            clin_gt = batch[-1].to(device) if use_aux else None
            hist, tgt = hist.to(device), tgt.to(device)
            out = _fwd(G, hist, cond, args.arch, args.mode)
            pred, clin_pred = out if use_aux else (out, None)

            if use_gan:
                oct_t = hist[:, -1]                   # 最近一张 = 判别器条件
                opt_d.zero_grad()
                s_real = D(oct_t, tgt)
                s_fake = D(oct_t, pred.detach())
                loss_d = 0.5 * (adv_fn(s_real, torch.ones_like(s_real)) +
                                adv_fn(s_fake, torch.zeros_like(s_fake)))
                loss_d.backward(); opt_d.step()
                d_sum += loss_d.item() * len(tgt)

            opt_g.zero_grad()
            loss_g = recon_fn(pred, tgt) + args.lambda_perc * perc_fn(pred, tgt)
            if use_aux:
                loss_g = loss_g + args.lambda_aux * nn.functional.mse_loss(clin_pred, clin_gt)
            if use_gan:
                s_g = D(hist[:, -1], pred)
                loss_g = loss_g + args.lambda_gan * adv_fn(s_g, torch.ones_like(s_g))
            loss_g.backward(); opt_g.step()
            g_sum += loss_g.item() * len(tgt)

        sch_g.step()
        if use_gan:
            sch_d.step()
        val_l1, ssim_raw, ssim_den = evaluate(G, val_dl, device, args.mode,
                                              args.arch, eval_blur)
        score = ssim_den if args.select_by == 'denoised' else ssim_raw
        is_best = score > best_ssim
        print(f"[{epoch:3d}/{args.epochs}]  G={g_sum/len(train_ds):.4f}  "
              f"val_L1={val_l1:.4f}  SSIM_raw={ssim_raw:.4f}  SSIM_denoised={ssim_den:.4f}"
              f"{'  <== best' if is_best else ''}", flush=True)

        if is_best:
            best_ssim = score
            atomic_torch_save(G.state_dict(), os.path.join(args.out, 'best.pth'))
            with open(os.path.join(args.out, 'best_metrics.txt'), 'w') as f:
                f.write(f"SSIM: {ssim_raw:.4f}\nSSIM_denoised: {ssim_den:.4f}\n"
                        f"epoch: {epoch}\nval_L1: {val_l1:.4f}\n"
                        f"select_by: {args.select_by}\n")

        state = {
            'epoch': epoch,
            'model': G.state_dict(),
            'optimizer_g': opt_g.state_dict(),
            'scheduler_g': sch_g.state_dict(),
            'best_ssim': best_ssim,
            'python_rng': random.getstate(),
            'numpy_rng': np.random.get_state(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        if use_gan:
            state.update({
                'discriminator': D.state_dict(),
                'optimizer_d': opt_d.state_dict(),
                'scheduler_d': sch_d.state_dict(),
            })
        atomic_torch_save(state, last_checkpoint)
        print(f"  checkpoint saved: {last_checkpoint} (epoch {epoch})", flush=True)

    print(f"Done. Best ({args.select_by}) SSIM: {best_ssim:.4f}")


if __name__ == '__main__':
    main()
