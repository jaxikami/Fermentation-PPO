"""Record (or check) the golden-master references.

Usage:
    python -m tests.golden.record                 # record every case
    python -m tests.golden.record env_safe_faults # record some cases
    python -m tests.golden.record --check         # compare a fresh run, write nothing

Each case runs in a fresh process (one subprocess per case), as the pytest does,
so module-level state never leaks from one case into the next.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import argparse
import os
import pickle
import subprocess
import sys
from pathlib import Path

REF_DIR = Path(__file__).resolve().parent / "ref"
ROOT = Path(__file__).resolve().parents[2]


def run_case(name):
    """Run one case in a fresh interpreter and return its trace."""
    code = ("import pickle, sys; from tests.golden.traces import CASES; "
            f"sys.stdout.buffer.write(pickle.dumps(CASES[{name!r}][0]()))")
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PYTHONHASHSEED="0")
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"case {name} failed:\n{res.stderr.decode(errors='replace')}")
    return pickle.loads(res.stdout)


def main():
    from tests.golden.compare import diff
    from tests.golden.traces import CASES
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=list(CASES))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    REF_DIR.mkdir(exist_ok=True)
    failed = 0
    for name in args.cases:
        trace = run_case(name)
        path = REF_DIR / f"{name}.pkl"
        if args.check:
            with open(path, "rb") as f:
                problems = diff(pickle.load(f), trace, CASES[name][1])
            failed += bool(problems)
            print(f"{name}: {'OK' if not problems else 'MISMATCH'}")
            for p in problems:
                print(f"    {p}")
        else:
            with open(path, "wb") as f:
                pickle.dump(trace, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"{name}: recorded ({path.stat().st_size / 1e3:.0f} kB)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
