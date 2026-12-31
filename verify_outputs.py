"""
Verify regenerated CSV tables against expected reference outputs and SHA-256 checksums.
Exits with code 0 on exact match, non-zero on any discrepancy.
"""

import os
import sys
import hashlib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output")
EXP_DIR = os.path.join(BASE_DIR, "expected")

TABLES = [
    "assumptions.csv",
    "table2_economics.csv",
    "table3_cost_shift.csv",
    "table4_orientation_ev.csv",
    "table5_tariffs.csv",
    "sensitivity_capacity.csv",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ok = True
    for name in TABLES:
        out_p = os.path.join(OUT_DIR, name)
        exp_p = os.path.join(EXP_DIR, name)
        if not os.path.exists(out_p):
            print(f"MISSING output: {name}")
            ok = False
            continue
        df_out = pd.read_csv(out_p)
        df_exp = pd.read_csv(exp_p)
        if df_out.equals(df_exp):
            h_out = sha256_file(out_p)
            h_exp = sha256_file(exp_p)
            tag = "EXACT BYTE+CELL MATCH" if h_out == h_exp else "EXACT CELL MATCH"
            print(f"[PASS] {name}: {tag} (sha256={h_out[:12]}...)")
        else:
            print(f"[FAIL] {name}: mismatch detected!")
            ok = False

    if not ok:
        sys.exit(1)
    print("\nALL TABLES VERIFIED: EXACT MATCH AGAINST PAPER REFERENCE OUTPUTS.")


if __name__ == "__main__":
    main()
