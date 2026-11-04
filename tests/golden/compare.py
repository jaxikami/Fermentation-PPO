"""Recursive comparison of two golden traces."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# Tolerances of the "torch" comparison (the "exact" one has none).
TORCH_RTOL = 1e-5
TORCH_ATOL = 1e-7


def diff(ref, new, mode, path="", out=None, limit=20):
    """Every mismatch between ``ref`` and ``new``, as 'path: detail' strings.

    Args:
        ref, new: Traces (dicts, lists, arrays, scalars).
        mode: "exact" (bitwise, NaN equals NaN) or "torch" (rtol / atol).
        path: Location prefix for messages.
        out: Accumulator (internal).
        limit: Stop after this many mismatches.

    Returns:
        List of mismatch messages (empty when the traces agree).
    """
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(ref, dict):
        if not isinstance(new, dict):
            out.append(f"{path}: dict vs {type(new).__name__}")
            return out
        if set(ref) != set(new):
            out.append(f"{path}: keys differ, missing {sorted(map(str, set(ref) - set(new)))}, "
                       f"extra {sorted(map(str, set(new) - set(ref)))}")
            return out
        for k in ref:
            diff(ref[k], new[k], mode, f"{path}/{k}", out, limit)
        return out
    if isinstance(ref, (list, tuple)):
        if not isinstance(new, (list, tuple)) or len(ref) != len(new):
            out.append(f"{path}: length {len(ref)} vs "
                       f"{len(new) if isinstance(new, (list, tuple)) else type(new).__name__}")
            return out
        for i, (a, b) in enumerate(zip(ref, new)):
            diff(a, b, mode, f"{path}[{i}]", out, limit)
        return out
    if ref is None or isinstance(ref, (str, bool)):
        if ref != new:
            out.append(f"{path}: {ref!r} vs {new!r}")
        return out
    a = np.asarray(ref)
    b = np.asarray(new)
    if a.shape != b.shape:
        out.append(f"{path}: shape {a.shape} vs {b.shape}")
        return out
    if a.dtype.kind in "biuf" and b.dtype.kind in "biuf":
        if mode == "exact":
            same = np.array_equal(a, b, equal_nan=a.dtype.kind == "f" or b.dtype.kind == "f")
        else:
            same = np.allclose(a, b, rtol=TORCH_RTOL, atol=TORCH_ATOL, equal_nan=True)
        if not same:
            with np.errstate(invalid="ignore"):
                err = np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)))
            out.append(f"{path}: max |diff| {err:.3e}")
        return out
    if not np.array_equal(a, b):
        out.append(f"{path}: {ref!r} vs {new!r}")
    return out
