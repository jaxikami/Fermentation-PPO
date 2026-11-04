"""Golden-master tests: a fresh run of every traced case must match tests/golden/ref/.

Environment and plant-simulator traces must match bitwise; agent traces
(which run torch, on the GPU when there is one) within rtol 1e-5.  The traces
end with RNG probes, so consuming random numbers in another order fails too.
Re-record only for an intended behaviour change:  python -m tests.golden.record
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import pickle

# ─── Third-Party ──────────────────────────────────────────────────────────────
import pytest

# ─── Local ────────────────────────────────────────────────────────────────────
from tests.golden.compare import diff
from tests.golden.record import REF_DIR, run_case
from tests.golden.traces import CASES


@pytest.mark.parametrize("name", list(CASES))
def test_golden(name):
    path = REF_DIR / f"{name}.pkl"
    assert path.exists(), f"no reference for {name}; run python -m tests.golden.record {name}"
    with open(path, "rb") as f:
        ref = pickle.load(f)
    problems = diff(ref, run_case(name), CASES[name][1])
    assert not problems, f"{name} differs from its reference:\n  " + "\n  ".join(problems)
