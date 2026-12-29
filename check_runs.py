"""
check_runs.py - report for the grid.

For every run in scenarios.py, works out the result whether a successful recovery or it exit halfway, then prints a summary.
"""
import os
import pandas as pd
import scenarios

BASE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE, "results", "logs")   # results logs: one CSV per finished run
OUT_DIR = os.path.join(BASE, "results", "output")           # printed output of each run (from run_all.py)


def status(run):
    # What happened to one run
    t = scenarios.tag(**run)

    if os.path.exists(os.path.join(LOG_DIR, f"{t}.csv")):
        return "completed"

    out_file = os.path.join(OUT_DIR, f"{t}.out")
    if not os.path.exists(out_file):
        return "not_started"

    text = open(out_file).read()
    if "nothing to reconstruct" in text:
        return "single_merger"
    if "below SNR 8" in text:
        return "below_snr"
    if "Traceback" in text:
        return "crashed"
    return "unfinished"


if __name__ == "__main__":
    rows = [{**r, "status": status(r)} for r in scenarios.all_runs()]
    df = pd.DataFrame(rows)

    table = pd.crosstab([df["env"], df["pop"], df["network"]], df["status"], margins=True)
    print(table.to_string())
