"""
run_all.py - run every combination in scenarios.py, a few at a time, skipping ones already done.

Usage (from this folder):  caffeinate -i python run_all.py
Options:  --workers        how many runs at once
          --env            only run one environment
          --limit          only run the first N (for testing)
          --retry-crashed  also rerun runs that crashed before
Safe to stop with Ctrl+C and restart: finished runs are skipped.
"""
import os, sys, time, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import scenarios
from check_runs import status, BASE, OUT_DIR

DONE = {"completed", "single_merger", "below_snr"}   # nothing left to do for these


def run_one(run):
    # Run run_one.py once, saving everything it prints to results/output/<tag>.out.
    t = scenarios.tag(**run)
    cmd = [sys.executable, "run_one.py", str(run["seed"]),
           "--env", run["env"], "--pop", run["pop"], "--network", run["network"]]

    # one CPU thread per run
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    start = time.time()
    with open(os.path.join(OUT_DIR, f"{t}.out"), "w") as out:
        subprocess.run(cmd, cwd=BASE, stdout=out, stderr=subprocess.STDOUT, env=env)
    return t, status(run), (time.time() - start) / 60


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--env", choices=scenarios.ENVS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-crashed", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    skip = DONE if args.retry_crashed else DONE | {"crashed"}
    todo = [r for r in scenarios.all_runs() if status(r) not in skip]
    if args.env:
        todo = [r for r in todo if r["env"] == args.env]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} runs to do, {args.workers} at a time", flush=True)

    pool = ThreadPoolExecutor(max_workers=args.workers)
    futures = [pool.submit(run_one, r) for r in todo]
    try:
        for i, f in enumerate(as_completed(futures), 1):
            t, st, minutes = f.result()
            print(f"[{i}/{len(todo)}] {t}: {st} ({minutes:.1f} min)", flush=True)
    except KeyboardInterrupt:
        print("\nStopping. Runs in progress will be redone next time.", flush=True)
        pool.shutdown(wait=False, cancel_futures=True)
        sys.exit(1)
    pool.shutdown()
    print("All done. Run: python check_runs.py", flush=True)
