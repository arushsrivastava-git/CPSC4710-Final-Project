"""Download the three UCI datasets into data/ and verify them against fixed SHA-256 checksums.

Breast Cancer Wisconsin ships with scikit-learn, so it needs no download. Spambase, MAGIC Gamma
Telescope and Covertype are fetched from the UCI Machine Learning Repository (the same URLs the
project used; see docs/DATA.md). Files that already exist with the right checksum are skipped, so
the script is safe to re-run. Only the Python standard library is used.

Usage:
    python scripts/download_data.py            # download what is missing, verify everything
    python scripts/download_data.py --check    # verify only, download nothing

If a download fails (no network, UCI unavailable), fetch the URLs printed below by hand, put the
files in data/, and run with --check.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases"

# (file name, URL, SHA-256 or None for the small description files that are not used by the code)
FILES = [
    ("spambase.data", f"{UCI}/spambase/spambase.data",
     "b1ef93de71f97714d3d7d4f58fc9f718da7bbc8ac8a150eff2778616a8097b12"),
    ("spambase.names", f"{UCI}/spambase/spambase.names", None),
    ("magic04.data", f"{UCI}/magic/magic04.data",
     "e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a"),
    ("magic04.names", f"{UCI}/magic/magic04.names", None),
    ("covtype.data.gz", f"{UCI}/covtype/covtype.data.gz",
     "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"),
    ("covtype.info", f"{UCI}/covtype/covtype.info", None),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "cpsc4710-reproducibility/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify existing files only; download nothing")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)

    failed = []
    for name, url, digest in FILES:
        path = DATA / name
        if not path.exists() and not args.check:
            print(f"downloading {name} ...", flush=True)
            try:
                download(url, path)
            except Exception as e:  # report and continue with the other files
                print(f"  FAILED: {type(e).__name__}: {e}\n  get it by hand from {url}")
                failed.append(name)
                continue
        if not path.exists():
            print(f"missing   {name}  (from {url})")
            failed.append(name)
        elif digest is None:
            print(f"ok        {name}  (description file, not checksummed)")
        elif sha256(path) == digest:
            print(f"ok        {name}  sha256 verified")
        else:
            print(f"MISMATCH  {name}: sha256 {sha256(path)} != expected {digest}. Delete it and re-run.")
            failed.append(name)

    needed = {n for n, _, d in FILES if d is not None}
    if needed & set(failed):
        print("\nSome required data files are missing or wrong; see docs/DATA.md.")
        return 1
    print("\nAll required data files are present and verified. Breast Cancer comes with scikit-learn.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
