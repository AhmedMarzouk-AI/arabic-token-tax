"""Load every corpus into one shape: (corpus, register, domain, doc_id, text).

Two families of data:

* parallel, where the same content exists in several languages or varieties
  (FLORES-200, Tatoeba, TED2020, Wikipedia). These give the "same content"
  multiplier.
* monolingual, where text exists in one variety only (the dialect corpus and
  the Egyptian corpus). These give tokens per word on real text, not a
  same-content ratio.
"""

from __future__ import annotations

import io
import zipfile

import pandas as pd

from .config import DIALECT_LABELS, FLORES_VARIETIES, RAW, SAMPLE, SEED

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _opus_lines(subdir: str, prefix: str, lang: str) -> list[str]:
    path = RAW / subdir / "ar-en.txt.zip"
    with zipfile.ZipFile(path) as zf:
        name = f"{prefix}.ar-en.{lang}"
        with zf.open(name) as handle:
            return io.TextIOWrapper(handle, encoding="utf-8").read().splitlines()


def _clean(text: str) -> str:
    return " ".join(str(text).split())


def _sample(frame: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame.reset_index(drop=True)
    return frame.sample(n=n, random_state=SEED).sort_index().reset_index(drop=True)


# --------------------------------------------------------------------------
# FLORES-200: the same 1,012 sentences in nine varieties
# --------------------------------------------------------------------------


def load_flores() -> pd.DataFrame:
    import pyarrow.parquet as pq

    path = RAW / "flores" / "flores200_devtest_pairs_shard0.parquet"
    wanted = set(FLORES_VARIETIES)
    rows = []
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(
        batch_size=100_000, columns=["id", "source_lang", "target_lang", "target"]
    ):
        frame = batch.to_pandas()
        mask = (frame.source_lang == "acm_Arab") & (frame.target_lang.isin(wanted))
        if mask.any():
            rows.append(frame[mask][["id", "target_lang", "target"]])
    long = pd.concat(rows).rename(columns={"id": "doc_id", "target_lang": "variety", "target": "text"})
    long["text"] = long["text"].map(_clean)
    long = long[long["text"].str.len() > 0]
    wide = long.pivot_table(index="doc_id", columns="variety", values="text", aggfunc="first")
    wide = wide.dropna().sort_index()
    print(f"  flores: {len(wide)} sentences x {wide.shape[1]} varieties")
    return wide.reset_index()


# --------------------------------------------------------------------------
# OPUS parallel pairs
# --------------------------------------------------------------------------

OPUS = {
    "tatoeba": {"prefix": "Tatoeba", "register": "MSA (everyday)", "domain": "short sentences"},
    "ted2020": {"prefix": "TED2020", "register": "MSA (spoken)", "domain": "talk transcripts"},
    "wikipedia": {"prefix": "Wikipedia", "register": "MSA", "domain": "encyclopedia"},
}


def load_opus(name: str) -> pd.DataFrame:
    spec = OPUS[name]
    ar = _opus_lines(name, spec["prefix"], "ar")
    en = _opus_lines(name, spec["prefix"], "en")
    if len(ar) != len(en):
        raise RuntimeError(f"{name}: {len(ar)} Arabic lines vs {len(en)} English lines")
    frame = pd.DataFrame({"ar": ar, "en": en})
    frame["ar"] = frame["ar"].map(_clean)
    frame["en"] = frame["en"].map(_clean)
    frame = frame[(frame.ar.str.len() > 0) & (frame.en.str.len() > 0)]
    frame = _sample(frame, SAMPLE[name])
    frame.insert(0, "doc_id", range(len(frame)))
    print(f"  {name}: {len(frame)} aligned pairs (register {spec['register']})")
    return frame


# --------------------------------------------------------------------------
# monolingual, dialect-labelled
# --------------------------------------------------------------------------


def load_dialect() -> pd.DataFrame:
    path = RAW / "dialect" / "train-00000-of-00001.parquet"
    frame = pd.read_parquet(path, columns=["text", "dialect"])
    frame["text"] = frame["text"].map(_clean)
    frame = frame[frame.text.str.len() > 0]
    frame["register"] = frame["dialect"].map(DIALECT_LABELS)
    frame = frame.dropna(subset=["register"])
    parts = [_sample(g, SAMPLE["dialect_per_label"]) for _, g in frame.groupby("register")]
    out = pd.concat(parts)
    out.insert(0, "doc_id", range(len(out)))
    print("  dialect corpus:", out.register.value_counts().to_dict())
    return out[["doc_id", "register", "text"]]


def load_egyptian() -> pd.DataFrame:
    import pyarrow.parquet as pq

    path = RAW / "egyptian" / "train-00000-of-00003.parquet"
    parquet = pq.ParquetFile(path)
    texts: list[str] = []
    for batch in parquet.iter_batches(batch_size=20_000, columns=["text"]):
        texts.extend(batch.column("text").to_pylist())
        if len(texts) >= SAMPLE["egyptian"] * 4:
            break
    frame = pd.DataFrame({"text": texts})
    frame["text"] = frame["text"].map(_clean)
    frame = frame[frame.text.str.len() >= 40]
    frame = _sample(frame, SAMPLE["egyptian"])
    frame.insert(0, "doc_id", range(len(frame)))
    frame["register"] = "Egyptian"
    print(f"  egyptian corpus: {len(frame)} documents")
    return frame[["doc_id", "register", "text"]]


# --------------------------------------------------------------------------
# one call that builds everything
# --------------------------------------------------------------------------


def build_all() -> dict:
    print("loading corpora")
    flores = load_flores()
    opus = {name: load_opus(name) for name in OPUS}
    dialect = load_dialect()
    egyptian = load_egyptian()

    mono = pd.concat([
        pd.DataFrame({
            "corpus": "dialect-corpus",
            "register": dialect["register"],
            "domain": "transcribed speech",
            "doc_id": dialect["doc_id"],
            "text": dialect["text"],
        }),
        pd.DataFrame({
            "corpus": "egyptian-1.9m",
            "register": egyptian["register"],
            "domain": "social / consumer",
            "doc_id": egyptian["doc_id"],
            "text": egyptian["text"],
        }),
        pd.DataFrame({
            "corpus": "tatoeba",
            "register": OPUS["tatoeba"]["register"],
            "domain": OPUS["tatoeba"]["domain"],
            "doc_id": opus["tatoeba"]["doc_id"],
            "text": opus["tatoeba"]["ar"],
        }),
        pd.DataFrame({
            "corpus": "ted2020",
            "register": OPUS["ted2020"]["register"],
            "domain": OPUS["ted2020"]["domain"],
            "doc_id": opus["ted2020"]["doc_id"],
            "text": opus["ted2020"]["ar"],
        }),
        pd.DataFrame({
            "corpus": "wikipedia",
            "register": OPUS["wikipedia"]["register"],
            "domain": OPUS["wikipedia"]["domain"],
            "doc_id": opus["wikipedia"]["doc_id"],
            "text": opus["wikipedia"]["ar"],
        }),
    ], ignore_index=True)

    return {"mono": mono, "flores": flores, "opus": opus}
