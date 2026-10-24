"""
时序数据集 —— 用病人过去 k 次随访的历史序列预测下一次。
借鉴 Sampathkumar: 用 LSTM 建模纵向(longitudinal)随访轨迹。

每个样本:
    history_imgs  [k, 1, H, W]   过去k次随访的OCT (oldest→newest, 最后一张=OCT_t)
    target_img    [1, H, W]      下一次随访 OCT_{t+1} (预测目标)
    cond_vec      [5]            [Δweek/104, cohort_TREX, cohort_Prime, BCVA/100, CST/900]
                                 (取最近一次历史的临床值 + 到target的间隔)
"""
import os
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .olives_pairs import (_parse_visit, _parse_scan_index,
                           DELTA_WEEK_MAX, BCVA_MAX, CST_MAX, COHORT_MAP,
                           train_val_split)

# TREX-DME 内部的三个随机分组(同药同病, 只有打针策略不同)
ARM_MAP = {'Monthly': 0, 'TREX': 1, 'GILA': 2}


def build_patient_block_condition_indices(df: pd.DataFrame, seed: int):
    """Assign each patient a different donor patient's ordered condition trajectory."""
    required = {'patient_id', 'eye_id', 'week_last', 'week_target', 'cohort'}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"patient-block shuffle missing columns: {sorted(missing)}")

    frame = df.reset_index(drop=True)
    patients = np.asarray(sorted(frame['patient_id'].unique(), key=str))
    if len(patients) < 2:
        raise ValueError("patient-block shuffle requires at least two patients")

    rng = np.random.default_rng(seed)
    for _ in range(10000):
        donors = rng.permutation(patients)
        if np.all(donors != patients):
            break
    else:
        raise RuntimeError("could not construct a patient derangement")

    donor_for = dict(zip(patients.tolist(), donors.tolist()))
    condition_indices = np.full(len(frame), -1, dtype=np.int64)
    visit_columns = ['eye_id', 'week_last', 'week_target']

    def ordered_visits(patient_id):
        rows = frame[frame['patient_id'] == patient_id].sort_values(
            visit_columns, kind='stable'
        )
        return [
            group.index.to_numpy(dtype=np.int64)
            for _, group in rows.groupby(visit_columns, sort=False)
        ]

    visits_by_patient = {
        patient_id: ordered_visits(patient_id) for patient_id in patients
    }
    for patient_id in patients:
        recipient_visits = visits_by_patient[patient_id]
        donor_visits = visits_by_patient[donor_for[patient_id]]
        for visit_index, recipient_rows in enumerate(recipient_visits):
            if len(recipient_visits) == 1:
                donor_visit_index = 0
            else:
                relative_position = visit_index / (len(recipient_visits) - 1)
                donor_visit_index = round(relative_position * (len(donor_visits) - 1))
            condition_indices[recipient_rows] = donor_visits[donor_visit_index][0]

    if np.any(condition_indices < 0):
        raise RuntimeError("patient-block shuffle left rows without donor conditions")

    same_cohort = []
    mapping = {}
    for patient_id in patients:
        donor_id = donor_for[patient_id]
        recipient_cohort = frame.loc[
            frame['patient_id'] == patient_id, 'cohort'
        ].iloc[0]
        donor_cohort = frame.loc[frame['patient_id'] == donor_id, 'cohort'].iloc[0]
        same_cohort.append(recipient_cohort == donor_cohort)
        mapping[str(patient_id)] = str(donor_id)

    summary = {
        'scheme': 'patient-block trajectory reassignment',
        'seed': int(seed),
        'n_patients': int(len(patients)),
        'n_rows': int(len(frame)),
        'fixed_patient_matches': int(
            sum(patient_id == donor_for[patient_id] for patient_id in patients)
        ),
        'same_cohort_donor_fraction': float(np.mean(same_cohort)),
        'patient_mapping': mapping,
    }
    return condition_indices, summary


def build_sequence_index(csv_path: str,
                         scan_indices: list = None,
                         history_len: int = 3,
                         horizon: int = 1) -> pd.DataFrame:
    """
    对每个 (eye, scan)，按 visit 排序，滑窗生成 (history[k] → target) 样本。
    需要至少 history_len+horizon 次连续随访。
    scan_indices: 默认 10 个中心切片。

    horizon = 预测多远。h=1 是"下一次随访"(默认)。

    【为什么要能拉长】TREX-DME 三个随机分组的真实 CST 变化(中位):
        h=1  Monthly -3   TREX -7   GILA -6    组间差距  4 µm   ← 只有一两个像素, 测不出来
        h=8  Monthly -23  TREX -39  GILA -57   组间差距 34 µm   ← 大 8.5 倍
    治疗效应是【累积】的。在单步上要模型分辨 4 µm, 是欠功率的实验设计 ——
    再怎么调模型也救不回来。拉长视野让效应攒出来, 才是对的问题。
    而且临床上医生真正想问的也是"照这个方案打下去, 半年后会怎样"。
    """
    if scan_indices is None:
        scan_indices = [15, 17, 19, 21, 23, 25, 27, 29, 31, 33]

    if csv_path.endswith('.xlsx'):
        df = pd.read_excel(csv_path)
        path_col = 'File_Path'
    else:
        df = pd.read_csv(csv_path)
        path_col = 'Path (Trial/Arm/Folder/Visit/Eye/Image Name)'

    df['_scan_idx'] = df[path_col].apply(_parse_scan_index)
    df = df[df['_scan_idx'].isin(scan_indices)].copy()
    df['visit']  = df[path_col].apply(_parse_visit)
    df['cohort'] = df[path_col].str.split('/').str[1]
    # TREX-DME 试验内部的【随机分组】: Monthly / TREX / GILA
    # 同一种药(雷珠单抗)、同一种病(DME)、随机分配的不同打针策略 —— 这是真正的治疗变量
    df['arm']    = df[path_col].str.split('/').str[2]

    has_pid = 'Patient_ID' in df.columns   # 患者级划分需要; xlsx 有此列
    samples = []
    k, h = history_len, horizon
    for (eye_id, scan_idx), grp in df.groupby(['Eye_ID', '_scan_idx']):
        grp = grp.sort_values('visit').reset_index(drop=True)
        # i = 历史结束后的第一个位置; target 再往后 h-1 步 (h=1 即紧邻的下一次)
        for i in range(k, len(grp) - h + 1):
            hist = grp.iloc[i - k:i]           # k 行历史 (oldest→newest)
            tgt  = grp.iloc[i + h - 1]         # target = 第 h 次之后的随访
            last = grp.iloc[i - 1]             # 最近一次历史 = OCT_t
            samples.append({
                'hist_paths':  list(hist[path_col].values),   # len k
                'hist_weeks':  list(hist['visit'].values),
                'target_path': tgt[path_col],
                'eye_id':      eye_id,
                # 患者级划分用 —— 一只眼唯一属于一个患者 (9 个患者有双眼, 按眼切会泄漏)
                'patient_id':  (last['Patient_ID'] if has_pid else eye_id),
                'cohort':      last['cohort'],
                'arm':         last['arm'],
                'week_last':   last['visit'],
                'week_target': tgt['visit'],
                'bcva_t':      last['BCVA'],
                'cst_t':       last['CST'],
                # target 那次随访的真实临床值 —— 临床结局验证用(不喂给模型)
                'bcva_t1':     tgt['BCVA'],
                'cst_t1':      tgt['CST'],
                # 为了复用 train_val_split(按 week_t/week_t1 过滤)
                'week_t':      last['visit'],
                'week_t1':     tgt['visit'],
            })
    return pd.DataFrame(samples)


class OLIVESSequenceDataset(Dataset):
    """
    返回 (history_imgs [k,1,H,W], target_img [1,H,W], cond_vec) 。
    所有 mode 都用 LSTM 历史; cond_vec 的维度取决于 mode:
      'a0': 无治疗条件 → 返回 (history, target)  两元组
      'a1': [Δweek]                              → dim=1
      'a2': [Δweek, cohort_0, cohort_1]          → dim=3
      'a3': [Δweek, cohort_0, cohort_1, bcva, cst] → dim=5
    """
    def __init__(self, seq_df: pd.DataFrame, img_root: str, mode: str = 'a3',
                 img_size: int = 256, augment: bool = False,
                 return_clinical: bool = False, shuffle_cond_seed: int = None,
                 shuffle_cond_patient_seed: int = None):
        # 'arm' = TREX-DME 内部随机分组作为治疗条件 (6 维, 干净的治疗变量)
        assert mode in ('a0', 'a1', 'a2', 'a3', 'arm1', 'arm')
        self.df       = seq_df.reset_index(drop=True)
        self.img_root = img_root
        self.mode     = mode
        self.augment  = augment
        self.return_clinical = return_clinical   # 辅助监督: 额外返回未来的 [BCVA, CST]
        if shuffle_cond_seed is not None and shuffle_cond_patient_seed is not None:
            raise ValueError("choose either row or patient-block condition shuffle")

        # 固定逐行置换: 可复现，但同一患者内的条件来源并不一致。
        self.cond_perm = None
        self.shuffle_summary = None
        if shuffle_cond_seed is not None:
            self.cond_perm = np.random.default_rng(shuffle_cond_seed).permutation(len(self.df))
            self.shuffle_summary = {
                'scheme': 'sample-row permutation',
                'seed': int(shuffle_cond_seed),
                'n_rows': int(len(self.df)),
            }
        elif shuffle_cond_patient_seed is not None:
            self.cond_perm, self.shuffle_summary = (
                build_patient_block_condition_indices(
                    self.df, shuffle_cond_patient_seed
                )
            )
        self.tfm      = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.df)

    def _load(self, rel_path: str) -> torch.Tensor:
        full = os.path.join(self.img_root, rel_path.lstrip('/'))
        return self.tfm(Image.open(full).convert('L'))       # (1, H, W)

    def _cond_vec(self, row) -> torch.Tensor:
        delta = (row['week_target'] - row['week_last']) / DELTA_WEEK_MAX
        if self.mode in ('arm', 'arm1'):
            # arm1: [Δ, Monthly, TREX, GILA]              —— 4 维 (只给治疗方案)
            # arm : [Δ, Monthly, TREX, GILA, BCVA, CST]   —— 6 维 (再加临床基线)
            arm_oh = [0.0, 0.0, 0.0]
            arm_oh[ARM_MAP[row['arm']]] = 1.0
            if self.mode == 'arm1':
                return torch.tensor([delta] + arm_oh, dtype=torch.float32)
            bcva = float(row['bcva_t']) / BCVA_MAX if not np.isnan(float(row['bcva_t'])) else 0.5
            cst  = float(row['cst_t'])  / CST_MAX  if not np.isnan(float(row['cst_t']))  else 0.5
            return torch.tensor([delta] + arm_oh + [bcva, cst], dtype=torch.float32)
        if self.mode == 'a1':
            return torch.tensor([delta], dtype=torch.float32)
        cohort_oh = [0.0, 0.0]
        cohort_oh[COHORT_MAP.get(row['cohort'], 0)] = 1.0
        if self.mode == 'a2':
            return torch.tensor([delta] + cohort_oh, dtype=torch.float32)
        bcva = float(row['bcva_t']) / BCVA_MAX if not np.isnan(float(row['bcva_t'])) else 0.5
        cst  = float(row['cst_t'])  / CST_MAX  if not np.isnan(float(row['cst_t']))  else 0.5
        return torch.tensor([delta] + cohort_oh + [bcva, cst], dtype=torch.float32)

    def __getitem__(self, idx):
        row  = self.df.iloc[idx]
        hist = [self._load(p) for p in row['hist_paths']]    # k × (1,H,W)
        tgt  = self._load(row['target_path'])                # (1,H,W)
        if self.augment and random.random() < 0.5:
            hist = [torch.flip(h, dims=[-1]) for h in hist]
            tgt  = torch.flip(tgt, dims=[-1])
        hist = torch.stack(hist, dim=0)                      # (k,1,H,W)
        # 负对照只替换条件来源；图像和预测目标仍属于当前样本。
        cond_row = self.df.iloc[self.cond_perm[idx]] if self.cond_perm is not None else row
        out = (hist, tgt) if self.mode == 'a0' else (hist, tgt, self._cond_vec(cond_row))
        if self.return_clinical:
            b1 = float(row['bcva_t1']); b1 = 50.  if np.isnan(b1) else b1
            c1 = float(row['cst_t1']);  c1 = 450. if np.isnan(c1) else c1
            out = out + (torch.tensor([b1 / BCVA_MAX, c1 / CST_MAX], dtype=torch.float32),)
        return out
