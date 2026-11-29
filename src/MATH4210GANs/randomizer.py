import numpy as np
import pandas as pd
from pathlib import Path

out_path = Path(__file__).resolve().parent / "randomREAL.csv"

rng = np.random.default_rng()
n = 500

df = pd.DataFrame({
    "exponential": rng.exponential(scale=2.0, size=n),   # mean = 2
    "normal":      rng.normal(loc=0, scale=1, size=n),   # N(0, 1)
    "binomial":    rng.binomial(n=10, p=0.3, size=n),    # Bin(10, 0.3)
    "poisson":     rng.poisson(lam=4, size=n),           # Poisson(4)
})
df["sum"] = df.sum(axis=1)

df.round(4).to_csv(out_path, index=False)
print("randomized :D")