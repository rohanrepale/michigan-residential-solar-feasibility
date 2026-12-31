"""
One-command reproduction script.
Regenerates every table CSV (assumptions, Table II economics, Table III cost-shift,
Table IV orientation/EV, Table V tariffs, capacity sensitivity) and Figs. 1 through 5.
"""

import solar_model
import generate_figures


def main():
    print("[1/2] Running 8,760-hour solar, storage, and utility cost-shift simulation...")
    solar_model.run_all_models()
    print("[2/2] Generating Figs. 1 through 5 (300 DPI)...")
    generate_figures.build_all_figures()
    print("Done. All tables are in output/ and all figures are in figures/.")


if __name__ == "__main__":
    main()
