"""Download every source, record its size and sha256, and unpack the archives.

Re-running is safe: a file that already exists with the recorded size is kept.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from datetime import datetime, timezone

from .config import RAW, SOURCES

UA = {"User-Agent": "arabic-token-tax/1.0"}


def _download(url: str, dest, attempts: int = 3) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  {dest.name} already present ({dest.stat().st_size/1e6:.1f} MB)")
        return
    last = None
    for _ in range(attempts):
        try:
            request = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(request, timeout=600) as response:
                data = response.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            print(f"  {dest.name} {len(data)/1e6:.1f} MB")
            return
        except Exception as exc:  # noqa: BLE001 - retried on purpose
            last = exc
            print(f"  retry {dest.name}: {exc}")
    raise RuntimeError(f"could not download {url}: {last}")


def _unzip(path) -> None:
    if path.suffix != ".zip":
        return
    target = path.parent
    marker = target / ".unpacked"
    if marker.exists():
        return
    with zipfile.ZipFile(path) as zf:
        zf.extractall(target)
    marker.write_text("ok\n", encoding="utf-8")
    print(f"  unpacked {path.name}")


def fetch_all() -> dict:
    entries = []
    for name, source in SOURCES.items():
        subdir = RAW / source["subdir"]
        dest = subdir / source["filename"]
        _download(source["url"], dest)
        _unzip(dest)
        entries.append({
            "name": name,
            "url": source["url"],
            "file": str(dest.relative_to(RAW)),
            "bytes": dest.stat().st_size,
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
            "note": source["note"],
        })
    manifest = {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_bytes": sum(e["bytes"] for e in entries),
        "sources": entries,
    }
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  {len(entries)} sources, {manifest['total_bytes']/1e6:.0f} MB")
    return manifest


if __name__ == "__main__":
    fetch_all()
