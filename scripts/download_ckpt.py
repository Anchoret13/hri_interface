#!/usr/bin/env python3
"""Mirror a public gs://openpi-assets prefix to a local dir via the GCS JSON API (anonymous, no gsutil).
Skips files already present with the right size. Parallel downloads."""
import concurrent.futures as cf
import json
import os
import sys
import urllib.request

BUCKET = "openpi-assets"
PREFIX = "checkpoints/polaris/pi05_droid_jointpos_polaris/"
STRIP = "checkpoints/polaris/"  # local layout starts at pi05_droid_jointpos_polaris/
DEST = "/home/stargazer/Desktop/UW_Madison/HAND/HRI/.cache/openpi/jax_ckpt"


def list_objects():
    items, token = [], None
    while True:
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?prefix={PREFIX}&maxResults=2000"
        if token:
            url += f"&pageToken={token}"
        with urllib.request.urlopen(url, timeout=60) as r:
            d = json.load(r)
        items += d.get("items", [])
        token = d.get("nextPageToken")
        if not token:
            return items


def fetch(obj):
    name = obj["name"]
    size = int(obj.get("size", 0))
    if name.endswith("/"):
        return ("skip-dir", name, 0)
    local = os.path.join(DEST, name[len(STRIP):] if name.startswith(STRIP) else name)
    if os.path.exists(local) and os.path.getsize(local) == size:
        return ("cached", name, size)
    os.makedirs(os.path.dirname(local), exist_ok=True)
    url = f"https://storage.googleapis.com/{BUCKET}/{name}"
    tmp = local + ".partial"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, local)
    return ("downloaded", name, size)


def main():
    items = list_objects()
    total = sum(int(o.get("size", 0)) for o in items)
    print(f"{len(items)} objects, {total/1024**3:.2f} GB -> {DEST}", flush=True)
    done = 0
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        for status, name, size in ex.map(fetch, items):
            done += size
            print(f"[{status:10s}] {name}  ({done/1024**3:.2f}/{total/1024**3:.2f} GB)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
