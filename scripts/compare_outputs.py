"""Check that regenerated tables match the committed ones, within a numeric tolerance.

Run this after any stage of ``reproduce.sh`` (or after running scripts by hand). Every scripted
output overwrites its committed file in place, so ``git`` already knows what changed; this script
compares each changed file with its committed version and says whether the difference is only
floating-point noise.

* ``.csv`` and ``.json``: numbers are compared with ``|a - b| <= atol + rtol * |b|``; all other
  values must be equal. Columns or keys that measure wall-clock time, or that record the git
  commit / timestamp of a run, are listed but never fail the check.
* ``.md``: lines are compared after the same numeric tolerance is applied to every number in them.
* ``.png`` / ``.npz`` / ``.pt``: binary files are re-encoded byte-differently on every machine, so
  they are reported as "regenerated" and not compared (their underlying numbers are in the tables).

Default tolerances fit outputs recomputed from committed runs. After surrogates are *refitted*
(``reproduce.sh`` stages surrogates0, surrogates, tuning, multiseed) results agree to about 1e-3,
not 1e-4, across platforms, and ``reproduce.sh`` then compares with ``--atol 1e-3 --rtol 5e-2``.

Usage:
    python scripts/compare_outputs.py                 # changed files under report/ and runs/
    python scripts/compare_outputs.py --ref HEAD --rtol 1e-3 --atol 1e-4 report/tables

Exit code 0 when every compared file matches, 1 otherwise. To throw away regenerated files and
return to the committed results: ``git checkout -- report runs docs``.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Columns/keys whose values legitimately change between machines or runs.
# best_epoch / epochs_run: when surrogates are refitted on another platform, float noise of ~1e-7 can move
# early stopping by some epochs; the fitted models' scores still agree (see README, "Determinism").
VOLATILE = re.compile(r"(seconds|timestamp|time|wall|per_epoch|s/fit|s/epoch|git_commit|git_dirty|^best_epoch$|^epochs_run$|^platform$|^python$|^torch$|^numpy$|^sklearn$|^machine$)", re.I)
# Short git commit hashes in backticks (run-provenance tables record the commit that generated them).
HASH = re.compile(r"`[0-9a-f]{7,40}\*?`")
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
BINARY = {".png", ".npz", ".pt", ".pdf", ".jpg"}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def committed(ref: str, path: str) -> str | None:
    try:
        return git("show", f"{ref}:{path}")
    except subprocess.CalledProcessError:
        return None


def close(a: float, b: float, rtol: float, atol: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= atol + rtol * abs(b)


def compare_csv(new: str, old: str, rtol: float, atol: float) -> tuple[bool, str]:
    a, b = pd.read_csv(io.StringIO(new)), pd.read_csv(io.StringIO(old))
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False, f"shape/columns differ: {a.shape} vs {b.shape}"
    worst, bad, skipped = 0.0, [], []
    for c in a.columns:
        if VOLATILE.search(str(c)):
            if not a[c].equals(b[c]):
                skipped.append(c)
            continue
        x, y = pd.to_numeric(a[c], errors="coerce"), pd.to_numeric(b[c], errors="coerce")
        numeric = x.notna() | y.notna()
        if (~numeric).any() and not a.loc[~numeric, c].astype(str).equals(b.loc[~numeric, c].astype(str)):
            bad.append(f"{c} (text)")
        xv, yv = x[numeric].to_numpy(float), y[numeric].to_numpy(float)
        if len(xv):
            ok = np.isclose(xv, yv, rtol=rtol, atol=atol, equal_nan=True)
            if not ok.all():
                bad.append(c)
            with np.errstate(invalid="ignore"):
                d = np.nanmax(np.abs(xv - yv)) if np.isfinite(xv - yv).any() else 0.0
            worst = max(worst, float(d))
    note = f"max |diff| {worst:.2e}"
    if skipped:
        note += f"; timing/provenance columns differ (ignored): {', '.join(skipped)}"
    return (not bad), (f"out of tolerance in: {', '.join(bad)}; " if bad else "") + note


def _flatten(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, o


def compare_json(new: str, old: str, rtol: float, atol: float) -> tuple[bool, str]:
    a, b = dict(_flatten(json.loads(new))), dict(_flatten(json.loads(old)))
    if a.keys() != b.keys():
        return False, f"keys differ: {sorted(set(a) ^ set(b))[:5]}"
    bad, worst = [], 0.0
    for k in a:
        if VOLATILE.search(re.split(r"[.\[]", k)[-1]) or k.split(".")[0] == "environment":
            continue
        x, y = a[k], b[k]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            worst = max(worst, abs(x - y))
            if not close(float(x), float(y), rtol, atol):
                bad.append(k)
        elif x != y:
            bad.append(k)
    return (not bad), (f"out of tolerance in: {', '.join(bad[:5])}; " if bad else "") + f"max |diff| {worst:.2e}"


def compare_md(new: str, old: str, rtol: float, atol: float) -> tuple[bool, str]:
    la, lb = new.splitlines(), old.splitlines()
    if len(la) != len(lb):
        return False, f"{len(la)} vs {len(lb)} lines"
    bad = 0
    for x, y in zip(la, lb):
        if x == y or HASH.sub("`#`", x) == HASH.sub("`#`", y):
            continue
        if NUM.sub("#", x) != NUM.sub("#", y):
            bad += 1
            continue
        nx, ny = [float(v) for v in NUM.findall(x)], [float(v) for v in NUM.findall(y)]
        # Markdown numbers are rounded for display, so allow one unit in the last printed digit.
        for sx, vx, vy in zip(NUM.findall(x), nx, ny):
            digits = len(sx.split(".")[1]) if "." in sx and "e" not in sx.lower() else 0
            if not close(vx, vy, rtol, max(atol, 10.0 ** -digits * 1.01)):
                bad += 1
                break
    return bad == 0, ("identical up to rounding" if bad == 0 else f"{bad} line(s) differ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=["report", "runs"], help="paths to check (default: report runs)")
    ap.add_argument("--ref", default="HEAD", help="git revision holding the committed results (default HEAD)")
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--atol", type=float, default=1e-4)
    args = ap.parse_args()

    changed = [p for p in git("diff", "--name-only", args.ref, "--", *args.paths).splitlines() if p]
    untracked = [p for p in git("ls-files", "--others", "--exclude-standard", "--", *args.paths).splitlines() if p]
    if not changed and not untracked:
        print("No regenerated file differs from the committed version: results reproduced exactly.")
        return 0

    n_ok = n_bad = n_bin = 0
    for path in changed:
        suffix = Path(path).suffix.lower()
        if suffix in BINARY:
            n_bin += 1
            continue
        old, new_path = committed(args.ref, path), ROOT / path
        if old is None or not new_path.exists():
            print(f"  ?    {path}: added or deleted")
            n_bad += 1
            continue
        new = new_path.read_text()
        try:
            if suffix == ".csv":
                ok, msg = compare_csv(new, old, args.rtol, args.atol)
            elif suffix == ".json":
                ok, msg = compare_json(new, old, args.rtol, args.atol)
            elif suffix in {".md", ".txt", ".yaml", ".yml"}:
                ok, msg = compare_md(new, old, args.rtol, args.atol)
            else:
                ok, msg = new == old, "text differs"
        except Exception as e:  # unparsable file: report it, keep going
            ok, msg = False, f"could not compare ({type(e).__name__}: {e})"
        n_ok, n_bad = n_ok + ok, n_bad + (not ok)
        print(f"  {'ok ' if ok else 'BAD'}  {path}: {msg}")
    for path in untracked:
        print(f"  new  {path}: not in {args.ref} (not compared)")
    print(f"\n{n_ok} file(s) match within rtol={args.rtol:g}, atol={args.atol:g}; {n_bad} differ; "
          f"{n_bin} binary file(s) regenerated (figures are not compared byte-for-byte).")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
