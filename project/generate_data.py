"""[Member A - مريم مصطفى فرغلى عمران]
Generate the team dataset: a server cooling down after its load is stopped.

Model (hidden truth):  T(t) = 25 + 60 * exp(-0.05 t)   [deg C, t in minutes]
Power draw:            P(t) = 200 + 300 * exp(-0.05 t)  [W]
Reading noise: uniform +-2 %.  Minute 25 temperature is missing.
Minute 30 temperature carries a KNOWN +4 % error (calibration check).
Run:  python generate_data.py
"""
import numpy as np

K, T_AMB, T0, SEED = 0.05, 25.0, 85.0, 42


def true_temp(t):
    return T_AMB + (T0 - T_AMB) * np.exp(-K * np.asarray(t, dtype=float))


def true_power(t):
    return 200.0 + 300.0 * np.exp(-K * np.asarray(t, dtype=float))


def generate(path="data.csv", original_path="data_original.csv"):
    rng = np.random.default_rng(SEED)
    t = np.arange(0, 49, 1.0)                       # 49 points, step 1 min
    T = true_temp(t) * (1 + rng.uniform(-0.02, 0.02, t.size))
    P = true_power(t) * (1 + rng.uniform(-0.02, 0.02, t.size))
    T[30] = true_temp(30) * 1.04                    # known 4 % error
    T_orig = T.copy()
    T_orig[25] = np.nan                             # missing value
    for p in (original_path, path):                 # original copy kept untouched
        with open(p, "w") as f:
            f.write("minute,temp_C,power_W\n")
            for a, b, c in zip(t, T_orig, P):
                f.write(f"{a:g},{'' if np.isnan(b) else f'{b:.4f}'},{c:.4f}\n")


if __name__ == "__main__":
    generate()
    print("wrote data_original.csv and data.csv")
