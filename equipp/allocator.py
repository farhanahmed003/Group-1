"""Safety-net rules (SR-01) and capacity-based flagging (FR-04)."""
import numpy as np
import pandas as pd
from . import config as C


def safety_net(df):
    """Conventional-complication rule, also baseline B1. NaN counts as 'not recorded'."""
    m = np.zeros(len(df), bool)
    for f in C.SAFETY_NET_RULE:
        m |= df[f].fillna(0).to_numpy() == 1
    return m


def allocate(score, safety, capacity):
    """Safety-net patients are always flagged (even above capacity); remaining capacity goes to the
    highest scores. Returns DataFrame(flag, reason, rank) and an overflow indicator."""
    n = len(score)
    cap = int(round(capacity * n)); n_rule = int(safety.sum()); extra = max(0, cap - n_rule)
    flag = safety.copy(); reason = np.where(safety, "safety_net", "none").astype(object)
    if extra:
        cand = np.where(~safety)[0]
        top = cand[np.argsort(-score[cand], kind="stable")[:extra]]
        flag[top] = True; reason[top] = "capacity"
    rank = np.empty(n, int); rank[np.argsort(-score, kind="stable")] = np.arange(1, n + 1)
    return pd.DataFrame({"flag": flag, "reason": reason, "rank": rank}), n_rule > cap


def score_only(score, k):
    """Pure top-k by score (used to compare ranking quality at equal volume)."""
    n = len(score); m = np.zeros(n, bool)
    m[np.argsort(-score, kind="stable")[:int(round(k * n))]] = True
    return m
