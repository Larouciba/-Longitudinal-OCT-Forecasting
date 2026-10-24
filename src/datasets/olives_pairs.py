import os
import re
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def _parse_visit(path: str) -> int:
    """
    Extract integer visit/week number from path.
    TREX DME  : .../V4/OD/...   → 4
    Prime_FULL: .../W0/OD/...   → 0
    """
    for p in path.split('/'):
        if len(p) > 1 and p[0] in ('V', 'W') and p[1:].isdigit():
            return int(p[1:])
    raise ValueError(f"No visit token found in: {path}")


def _parse_scan_index(path: str) -> int:
    """
    Extract 0-based scan index from filename.
    TREX: TREXW_000024.tif → 24
    Prime: 24.png          → 24
    """
    name = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r'(\d+)$', name)
    if m:
        return int(m.group(1))
    raise ValueError(f"Cannot parse scan index from: {path}")


def build_pair_index(csv_path: str,
                     scan_indices: list = None) -> pd.DataFrame:
    """
    Build consecutive-visit pairs from Clinical_Data_Images.xlsx (or .csv).
    scan_indices: list of 0-based B-scan indices to include per volume.
                  Default [20,22,24,26,28] = 5 central slices of 49.
                  Each (eye, visit_t, visit_t1, scan) becomes one training pair.
    Returns DataFrame with columns:
        path_t, path_t1, eye_id, patient_id, cohort,
        week_t, week_t1, bcva_t, cst_t
    """
    if scan_indices is None:
        scan_indices = [20, 22, 24, 26, 28]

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

    pairs = []
    for (eye_id, scan_idx), grp in df.groupby(['Eye_ID', '_scan_idx']):
        grp = grp.sort_values('visit').reset_index(drop=True)
        for i in range(len(grp) - 1):
            row_t  = grp.iloc[i]
            row_t1 = grp.iloc[i + 1]
            pairs.append({
                'path_t':     row_t[path_col],
                'path_t1':    row_t1[path_col],
                'eye_id':     eye_id,
                'patient_id': row_t['Patient_ID'],
                'cohort':     row_t['cohort'],
                'week_t':     row_t['visit'],
                'week_t1':    row_t1['visit'],
                'bcva_t':     row_t['BCVA'],
                'cst_t':      row_t['CST'],
                'bcva_t1':    row_t1['BCVA'],   # 未来随访真实值 (ground truth)
                'cst_t1':     row_t1['CST'],
            })
    return pd.DataFrame(pairs)


DELTA_WEEK_MAX = 104.0   # OLIVES 里最大间隔，用于归一化
BCVA_MAX       = 100.0
CST_MAX        = 900.0

COHORT_MAP = {'TREX DME': 0, 'Prime_FULL': 1}


class OLIVESPairDataset(Dataset):
    """
    Returns (oct_t, oct_t1, cond_vec) pairs.
    cond_vec 的维度取决于 mode:
      'a0': 不返回 cond_vec（返回 None）
      'a1': [delta_week_norm]                              → dim=1
      'a2': [delta_week_norm, cohort_0, cohort_1]          → dim=3
      'a3': [delta_week_norm, cohort_0, cohort_1, bcva_t_norm, cst_t_norm]  → dim=5
    """
    def __init__(self, pair_df: pd.DataFrame, img_root: str,
                 mode: str = 'a0', img_size: int = 256, augment: bool = False):
        assert mode in ('a0', 'a1', 'a2', 'a3')
        self.df       = pair_df.reset_index(drop=True)
        self.img_root = img_root
        self.mode     = mode
        self.augment  = augment
        self.tfm      = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.df)

    def _load(self, rel_path: str) -> torch.Tensor:
        full = os.path.join(self.img_root, rel_path.lstrip('/'))
        return self.tfm(Image.open(full).convert('L'))   # (1, H, W)

    def _cond_vec(self, row) -> torch.Tensor:
        delta = (row['week_t1'] - row['week_t']) / DELTA_WEEK_MAX
        if self.mode == 'a1':
            return torch.tensor([delta], dtype=torch.float32)

        cohort_oh = [0.0, 0.0]
        cohort_oh[COHORT_MAP.get(row['cohort'], 0)] = 1.0
        if self.mode == 'a2':
            return torch.tensor([delta] + cohort_oh, dtype=torch.float32)

        # a3
        bcva = float(row['bcva_t']) / BCVA_MAX if not np.isnan(float(row['bcva_t'])) else 0.5
        cst  = float(row['cst_t'])  / CST_MAX  if not np.isnan(float(row['cst_t']))  else 0.5
        return torch.tensor([delta] + cohort_oh + [bcva, cst], dtype=torch.float32)

    def __getitem__(self, idx):
        row    = self.df.iloc[idx]
        oct_t  = self._load(row['path_t'])
        oct_t1 = self._load(row['path_t1'])
        if self.augment and random.random() < 0.5:
            oct_t  = torch.flip(oct_t,  dims=[-1])
            oct_t1 = torch.flip(oct_t1, dims=[-1])
        if self.mode == 'a0':
            return oct_t, oct_t1
        return oct_t, oct_t1, self._cond_vec(row)


def train_val_split(pair_df: pd.DataFrame, val_ratio: float = 0.2,
                    seed: int = 42, min_delta_week: int = 0,
                    stratify: str = None):
    """
    Split by Eye_ID to prevent data leakage.
    min_delta_week: filter out pairs where the visit interval is too short.

    stratify: 列名 (如 'arm')。按该列【分层】抽验证眼 —— 保证每个随机分组
        在验证集里都有代表。三臂比较必须这么做, 否则:
            纯随机洗牌 + horizon=8  →  验证集 Monthly/TREX/GILA = 3/5/1 只眼
            GILA 只剩 1 只眼, 按分组拆开的决定性检验根本做不了。
        默认 None = 保持原行为(其他实验不受影响)。
    """
    if min_delta_week > 0:
        pair_df = pair_df[
            (pair_df['week_t1'] - pair_df['week_t']) >= min_delta_week
        ].reset_index(drop=True)
    rng = np.random.default_rng(seed)

    if stratify is not None:
        val_ids = set()
        eye2g = pair_df.groupby('eye_id')[stratify].first()
        for g, eyes in eye2g.groupby(eye2g).groups.items():
            e = np.array(sorted(eyes))
            rng.shuffle(e)
            val_ids |= set(e[:max(1, int(round(len(e) * val_ratio)))])
    else:
        eye_ids = pair_df['eye_id'].unique()
        rng.shuffle(eye_ids)
        val_ids = set(eye_ids[:max(1, int(len(eye_ids) * val_ratio))])

    train = pair_df[~pair_df['eye_id'].isin(val_ids)].reset_index(drop=True)
    val   = pair_df[pair_df['eye_id'].isin(val_ids)].reset_index(drop=True)
    return train, val


def patient_fold_split(df: pd.DataFrame, n_folds: int = 3, fold: int = 0,
                       seed: int = 42):
    """
    【患者级】K 折划分 —— 防患者泄漏 (9 个患者有双眼, 按 Eye_ID 切会把同人双眼一训一验)。
    按 Patient_ID 分折: 同一患者的所有眼/切片/随访永远在同一侧。
        n_folds : 折数 (默认 3)
        fold    : 取第几折作验证 (0..n_folds-1)
        seed    : 患者洗牌种子 (固定 → 可复现; 换 seed = 换划分)
    返回 (train_df, val_df)。
    需要 df 含 'patient_id' 列 (build_sequence_index 已提供)。
    """
    if 'patient_id' not in df.columns:
        raise KeyError("patient_fold_split 需要 'patient_id' 列; 请用新版 build_sequence_index")
    pids = np.array(sorted(df['patient_id'].unique()))
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if n_folds > len(pids):
        raise ValueError("n_folds cannot exceed the number of patients")
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds - 1}]")
    np.random.default_rng(seed).shuffle(pids)
    val_ids = set(np.array_split(pids, n_folds)[fold])
    train = df[~df['patient_id'].isin(val_ids)].reset_index(drop=True)
    val   = df[df['patient_id'].isin(val_ids)].reset_index(drop=True)
    return train, val
