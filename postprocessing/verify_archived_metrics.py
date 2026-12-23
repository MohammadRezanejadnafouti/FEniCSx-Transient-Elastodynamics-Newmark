"""Verify the archived NRMSE using the full-history-interpolated reference grid.

No FEniCSx, solver execution or large explicit source CSV is required.
"""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "data" / "case_summary.csv"
PATHS = {
    "implicit_q2_16": ROOT / "implicit/Q2_16x2x2",
    "implicit_q2_8": ROOT / "mesh_study/implicit_Q2_8x2x2",
    "explicit_q2_16": ROOT / "explicit/Q2_16x2x2",
    "explicit_q2_16_visualization": ROOT / "explicit/Q2_16x2x2_visualization",
    "explicit_q2_8": ROOT / "mesh_study/explicit_Q2_8x2x2",
    "explicit_q1_16": ROOT / "mesh_study/explicit_Q1_16x2x2",
    "explicit_q1_8": ROOT / "mesh_study/explicit_Q1_8x2x2",
    "explicit_q1_1": ROOT / "mesh_study/explicit_Q1_1x1x1",
}

def main():
    integrate = getattr(np, "trapezoid", None) or np.trapz
    with SUMMARY.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        file = PATHS[row["case"]] / "archived_results/reference_grid.csv"
        x = np.loadtxt(file, delimiter=",", skiprows=1)
        tau, fem, ref = x[:, 1], x[:, 2:4], x[:, 4:6]
        assert len(x) == 5001 and np.all(np.diff(tau) > 0)
        errors = (fem-ref)**2
        scale = ref**2
        vals = [
            100*np.sqrt(integrate(errors[:, k],tau)/integrate(scale[:, k],tau))
            for k in range(2)
        ]
        vals.append(100*np.sqrt(integrate(errors.sum(axis=1),tau)/integrate(scale.sum(axis=1),tau)))
        keys = ("nrmse_y_percent", "nrmse_z_percent", "nrmse_yz_percent")
        np.testing.assert_allclose(vals,[float(row[k]) for k in keys],atol=1e-9,rtol=0)
        print(f"{row['case']}: y={vals[0]:.6f}%, z={vals[1]:.6f}%, combined={vals[2]:.6f}%")
    print("All archived metrics verified.")

if __name__ == "__main__":
    main()
