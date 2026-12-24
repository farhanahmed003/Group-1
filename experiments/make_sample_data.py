"""Write a small deterministic sample of the synthetic cohort to data/sample_cohort.csv."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from equipp import synth, config as C
df = synth.generate(2000, C.SEED + 99)
df.to_csv(os.path.join(os.path.dirname(__file__), "..", "data", "sample_cohort.csv"), index=False)
print("wrote data/sample_cohort.csv", df.shape)
