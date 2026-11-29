#!/usr/bin/env python3
"""Download benchmark datasets from the FIMI repository into data/raw/.

    python scripts/download_datasets.py              # the default set (about 45 MB)
    python scripts/download_datasets.py --all        # every dataset below (about 70 MB)
    python scripts/download_datasets.py chess retail # only these
    python scripts/download_datasets.py --list
"""

import argparse
import gzip
import shutil
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://fimi.uantwerpen.be/data/"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# name -> (file on the server, download size in MB, kind)
DATASETS = {
    "chess":       ("chess.dat",          0.3, "dense"),
    "mushroom":    ("mushroom.dat",       0.6, "dense"),
    "connect":     ("connect.dat",        9.3, "dense"),
    "pumsb":       ("pumsb.dat",         16.7, "dense"),
    "accidents":   ("accidents.dat.gz",   5.8, "dense"),
    "retail":      ("retail.dat",         4.2, "sparse"),
    "T10I4D100K":  ("T10I4D100K.dat",     4.0, "sparse, synthetic (IBM generator)"),
    "T40I10D100K": ("T40I10D100K.dat",   15.5, "sparse, synthetic (IBM generator)"),
    "kosarak":     ("kosarak.dat.gz",    12.8, "sparse, large"),
}
# Everything used by run_benchmark.py (default and --quick), plus retail.
DEFAULT = ["chess", "mushroom", "accidents", "retail", "T10I4D100K", "T40I10D100K", "kosarak"]


def download(name: str, force: bool) -> None:
    remote, size_mb, _ = DATASETS[name]
    target = RAW_DIR / f"{name}.dat"
    if target.exists() and not force:
        print(f"  {name:12s} already present ({target.stat().st_size / 1e6:.1f} MB)")
        return
    url = BASE_URL + remote
    print(f"  {name:12s} downloading {url} ({size_mb} MB) ...", flush=True)
    tmp = target.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        if remote.endswith(".gz"):
            with gzip.GzipFile(fileobj=resp) as gz:
                shutil.copyfileobj(gz, out)
        else:
            shutil.copyfileobj(resp, out)
    tmp.replace(target)
    print(f"  {name:12s} saved to {target.relative_to(RAW_DIR.parent.parent)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="datasets to fetch (default: %s)" % ", ".join(DEFAULT))
    parser.add_argument("--all", action="store_true", help="fetch every known dataset")
    parser.add_argument("--force", action="store_true", help="download again even if present")
    parser.add_argument("--list", action="store_true", help="list the known datasets and exit")
    args = parser.parse_args()

    if args.list:
        for name, (remote, size, kind) in DATASETS.items():
            print(f"{name:12s} {size:5.1f} MB  {kind}")
        return 0

    names = list(DATASETS) if args.all else (args.names or DEFAULT)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        parser.error("unknown dataset(s): " + ", ".join(unknown) + " (see --list)")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Datasets -> {RAW_DIR}")
    for name in names:
        try:
            download(name, args.force)
        except OSError as exc:
            print(f"  {name:12s} FAILED: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
