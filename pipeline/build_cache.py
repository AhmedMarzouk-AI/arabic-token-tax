"""Build the corpus cache once, so measurement runs do not re-read 500 MB.

Writes to data/processed/cache/:

* mono.parquet           every monolingual document with corpus, register, domain
* flores.parquet         the 1,012 FLORES sentences, one column per variety
* opus_<name>.parquet    aligned Arabic/English pairs per OPUS corpus
"""

from __future__ import annotations

from . import corpora
from .config import PROCESSED

CACHE = PROCESSED / "cache"


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    data = corpora.build_all()
    data["mono"].to_parquet(CACHE / "mono.parquet", index=False)
    data["flores"].to_parquet(CACHE / "flores.parquet", index=False)
    for name, frame in data["opus"].items():
        frame.to_parquet(CACHE / f"opus_{name}.parquet", index=False)
    print(f"cached corpora in {CACHE}")


if __name__ == "__main__":
    main()
