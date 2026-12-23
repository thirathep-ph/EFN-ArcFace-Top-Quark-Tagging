"""Download Top Tagging Reference Dataset from Zenodo (record 2603256)."""

import argparse
import json
import os
import sys
import urllib.request

ZENODO_RECORD = "https://zenodo.org/api/records/2603256"
FILES = ["train.h5", "val.h5", "test.h5"]


def remote_sizes():
    """Expected byte size per file from the Zenodo record, or {} if unreachable."""
    try:
        with urllib.request.urlopen(f"{ZENODO_RECORD}?size=10", timeout=30) as r:
            rec = json.load(r)
        return {f["key"]: f["size"] for f in rec["files"]}
    except Exception as exc:  # offline / API change: fall back to >100 MB heuristic
        print(f"WARNING: could not read Zenodo record ({exc!r}); "
              "falling back to a size heuristic only")
        return {}


def _progress(block_count, block_size, total_size):
    downloaded = block_count * block_size
    if total_size and total_size > 0:
        percent = min(100, int(100 * downloaded / total_size))
        sys.stdout.write(f"\r  {percent}% ({downloaded / 1e9:.2f} GB)")
    else:
        sys.stdout.write(f"\r  {downloaded / 1e9:.2f} GB")
    sys.stdout.flush()


def download_file(url, dest):
    print(f"Downloading {url}")
    print(f"  -> {dest}")
    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print()


def main():
    parser = argparse.ArgumentParser(description="Download Top Tagging dataset")
    parser.add_argument("--dest", type=str, default="data/top_tagging",
                        help="Destination directory (default: data/top_tagging)")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    sizes = remote_sizes()

    def complete(fname):
        dest = os.path.join(args.dest, fname)
        if not os.path.exists(dest):
            return False
        if fname in sizes:
            return os.path.getsize(dest) == sizes[fname]
        return os.path.getsize(dest) > 100_000_000

    for fname in FILES:
        dest = os.path.join(args.dest, fname)
        if complete(fname):
            print(f"{fname} already present and complete, skipping")
            continue
        if os.path.exists(dest):
            print(f"{fname} present but incomplete (wrong size); re-downloading")
        url = f"{ZENODO_RECORD}/files/{fname}/content"
        download_file(url, dest)
        if fname in sizes and os.path.getsize(dest) != sizes[fname]:
            raise SystemExit(
                f"ERROR: {fname} downloaded size {os.path.getsize(dest)} "
                f"!= expected {sizes[fname]}; delete and retry")

    total = sum(os.path.getsize(os.path.join(args.dest, f)) for f in FILES)
    print(f"Done. Total {total / 1e9:.2f} GB in {args.dest}")


if __name__ == "__main__":
    main()