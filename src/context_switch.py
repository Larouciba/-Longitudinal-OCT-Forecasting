"""Matched vs. altered auxiliary input for the paired evaluation (Sec. 3.4).

The altered input switches the cohort--interval combination to a supported
value from the other cohort, keeping BCVA and CST fixed:
    TREX-DME (delta=1, TREX)  ->  (delta=4, PRIME)
    PRIME    (delta=4, PRIME) ->  (delta=1, TREX)
"""
import numpy as np
import torch

from datasets.olives_pairs import DELTA_WEEK_MAX, BCVA_MAX, CST_MAX

# Representative intervals that occur in each cohort's training data.
TREX_DELTA = 1.0     # TREX-DME: delta in {1, 2}
PRIME_DELTA = 4.0    # PRIME: delta in {4, 8, ...}; 4 is the most common


def cond_vec(delta, is_trex, bcva, cst):
    """Same encoding as OLIVESSequenceDataset._cond_vec."""
    oh = [1.0, 0.0] if is_trex else [0.0, 1.0]   # COHORT_MAP: TREX DME=0, Prime=1
    return torch.tensor([delta / DELTA_WEEK_MAX] + oh +
                        [bcva / BCVA_MAX, cst / CST_MAX], dtype=torch.float32)


def facts(row):
    is_trex = (row['cohort'] == 'TREX DME')
    bcva = float(row['bcva_t']); bcva = 50.  if np.isnan(bcva) else bcva
    cst  = float(row['cst_t']);  cst  = 450. if np.isnan(cst)  else cst
    # Altered input = the other cohort's supported cohort--interval value.
    cf_trex  = not is_trex
    cf_delta = TREX_DELTA if cf_trex else PRIME_DELTA
    return is_trex, bcva, cst, cf_trex, cf_delta
