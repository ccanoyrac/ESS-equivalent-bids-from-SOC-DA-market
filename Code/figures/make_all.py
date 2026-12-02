"""All figures of the report from the results in Code/results (about 15 minutes the first time: the offer prices and the
LEAR selection are rebuilt once and cached in results/). Output: Code/figures/out."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))

for s in ["fig_system.py", "fig_lear.py", "fig_main.py", "fig_coordination.py", "fig_grid.py", "fig_offers.py"]:
    print("--", s, flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, s)], cwd=HERE, check=True)
