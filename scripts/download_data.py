"""Download the two public datasets used in this project (resumable, verified).

    python scripts/download_data.py                 # both datasets -> data/raw/
    python scripts/download_data.py --only opsd     # just the OPSD hourly time series

* OPSD  - Open Power System Data, "Time series" package v2020-10-06, 60-minute single-index CSV
          (ENTSO-E Transparency load + renewable generation for European countries, 2015-2020).
* UCI   - "Individual household electric power consumption" (UCI ML repository id 235),
          1-minute readings of one house near Paris, Dec 2006 - Nov 2010, with 3 sub-meters.

Downloads go to a `.part` file and resume with HTTP Range requests if interrupted.
"""
import argparse
import hashlib
import os
import sys
import time
import urllib.request
import zipfile

DATASETS = {
    "opsd": {
        "url": "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv",
        "file": "opsd_time_series_60min_singleindex.csv",
        "size": 130339665,
    },
    "uci": {
        "url": "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip",
        "file": "uci_household_power_consumption.zip",
        "size": None,
    },
}


def _remote_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        n = r.headers.get("Content-Length")
        return int(n) if n else None


def download(url, dest, expected_size=None, retries=8, chunk=1 << 20):
    if os.path.exists(dest) and (expected_size is None or os.path.getsize(dest) == expected_size):
        print(f"[skip] {dest} already present ({os.path.getsize(dest) / 1e6:.1f} MB)")
        return dest
    part = dest + ".part"
    total = expected_size or _remote_size(url)
    for attempt in range(1, retries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if total and have >= total:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:          # server ignored Range -> restart
                    f.seek(0), f.truncate()
                    have = 0
                t0, done = time.time(), have
                while True:
                    buf = r.read(chunk)
                    if not buf:
                        break
                    f.write(buf)
                    done += len(buf)
                    if total:
                        sys.stdout.write(f"\r  {os.path.basename(dest)}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB")
                        sys.stdout.flush()
            print()
            if total is None or os.path.getsize(part) >= total:
                break
        except Exception as e:  # network hiccup: back off and resume
            wait = min(60, 2 ** attempt)
            print(f"\n  attempt {attempt} failed ({e}); resuming in {wait}s")
            time.sleep(wait)
    else:
        raise RuntimeError(f"could not download {url}")
    if total and os.path.getsize(part) != total:
        raise RuntimeError(f"size mismatch for {dest}: {os.path.getsize(part)} != {total}")
    os.replace(part, dest)
    print(f"[ok] {dest}  sha256={sha256(dest)[:16]}...")
    return dest


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--only", choices=list(DATASETS), default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, d in DATASETS.items():
        if args.only and name != args.only:
            continue
        print(f"== {name}: {d['url']}")
        path = download(d["url"], os.path.join(args.out, d["file"]), d["size"])
        if path.endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                for member in z.namelist():
                    target = os.path.join(args.out, os.path.basename(member))
                    if member.endswith("/") or os.path.exists(target):
                        continue
                    with z.open(member) as src, open(target, "wb") as dst:
                        dst.write(src.read())
                    print(f"  extracted {target}")


if __name__ == "__main__":
    main()
