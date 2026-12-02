"""Download the Panasonic 18650PF Li-ion dataset (Kollmeyer, 2018, Mendeley Data,
doi:10.17632/wykht8y7tg.1, CC BY 4.0) keeping the original folder structure.
Each file is checked against the SHA-256 hash published by Mendeley.

Usage: python download_panasonic.py <output_dir>
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

API = "https://data.mendeley.com/public-api/datasets/wykht8y7tg"


HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) python-urllib"}


def fetch(url, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
        return r.read()


def get_json(url):
    return json.loads(fetch(url))


def main(out_dir):
    out = Path(out_dir)
    meta = get_json(API)
    folders = {f["id"]: f for f in get_json(f"{API}/folders/{meta['version']}")}

    def folder_path(fid):
        parts = []
        while fid in folders:
            parts.append(folders[fid]["name"])
            fid = folders[fid].get("parent_id")
        return Path(*reversed(parts)) if parts else Path()

    ok = bad = skipped = 0
    for f in meta["files"]:
        cd = f["content_details"]
        dest = out / folder_path(f.get("folder_id")) / f["filename"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == cd["sha256_hash"]:
            skipped += 1
            continue
        data = fetch(cd["download_url"], timeout=300)
        if hashlib.sha256(data).hexdigest() != cd["sha256_hash"]:
            print("HASH MISMATCH", dest)
            bad += 1
            continue
        dest.write_bytes(data)
        ok += 1
    (out / "_mendeley_metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"downloaded={ok} already_present={skipped} hash_mismatch={bad}")


if __name__ == "__main__":
    main(sys.argv[1])
