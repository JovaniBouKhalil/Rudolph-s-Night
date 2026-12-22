"""Train several seeds (and configurations) in parallel, one process per run.

Usage:
  python scripts/run_seeds.py --name dqn_memory --seeds 0 1 2 3 4
  python scripts/run_seeds.py --name dqn_nomemory --seeds 0 1 2 3 4 --extra --no-memory
  python scripts/run_seeds.py --name quick --seeds 0 --extra --total-steps 50000
Logs go to runs/<name>/seed<k>/train.log.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="arguments passed to train.py, e.g. --no-memory --total-steps 200000")
    args = p.parse_args()

    procs = []
    for s in args.seeds:
        out = ROOT / "runs" / args.name / f"seed{s}"
        out.mkdir(parents=True, exist_ok=True)
        log = open(out / "train.log", "w")
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--name", args.name,
               "--seed", str(s), *args.extra]
        procs.append((s, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT),
                      log))
        print("started seed", s, ":", " ".join(cmd[1:]))
    failed = []
    for s, proc, log in procs:
        if proc.wait() != 0:
            failed.append(s)
        log.close()
    print("all done" if not failed else f"FAILED seeds: {failed} (see train.log)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
