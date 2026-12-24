import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from equipp import synth, config as C

_cache = {}
def cohort(n=30000, seed=77, **kw):
    key = (n, seed, str(kw))
    if key not in _cache:
        _cache[key] = synth.generate(n, seed, **kw)
    return _cache[key].copy()

def parts(df, seed=1):
    idx = np.random.default_rng(seed).permutation(len(df)); n = len(df)
    return [df.iloc[idx[:n // 4]].reset_index(drop=True), df.iloc[idx[n // 4:n // 2]].reset_index(drop=True), df.iloc[idx[n // 2:]].reset_index(drop=True)]
