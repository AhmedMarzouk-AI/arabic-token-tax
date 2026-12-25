"""Measure tokens per tokenizer, then merge the parts into the final tables.

Runs are split by tokenizer so each one fits in a small memory budget and a
short time budget:

    python -m pipeline.measure --only o200k,cl100k
    python -m pipeline.measure --merge

Each run writes data/processed/partial/<tokenizer>.json. The merge step writes
the CSV tables and results.json, which the README is rendered from.
"""

from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import pandas as pd

from .config import FLORES_VARIETIES, PROCESSED, SEED, TOKENIZERS
from .tokenizers import Counter, chars, words

CACHE = PROCESSED / "cache"
PARTIAL = PROCESSED / "partial"


def _load_cache():
    mono = pd.read_parquet(CACHE / "mono.parquet")
    flores = pd.read_parquet(CACHE / "flores.parquet")
    opus = {
        name: pd.read_parquet(CACHE / f"opus_{name}.parquet")
        for name in ("tatoeba", "ted2020", "wikipedia")
    }
    return mono, flores, opus


def run_one(spec: dict) -> dict:
    mono, flores, opus = _load_cache()
    counter = Counter(spec)
    print(f"  {spec['key']:10s} vocab {counter.vocab_size:>7,}  {spec['label']}")

    mono_rows = []
    for (corpus, register, domain), frame in mono.groupby(
        ["corpus", "register", "domain"], sort=False
    ):
        texts = frame["text"].tolist()
        tokens = counter.count(texts)
        n_words = sum(words(t) for t in texts)
        n_chars = sum(chars(t) for t in texts)
        mono_rows.append({
            "corpus": corpus,
            "register": register,
            "domain": domain,
            "documents": len(texts),
            "words": n_words,
            "chars": n_chars,
            "tokenizer": spec["key"],
            "tokens": tokens,
            "tokens_per_word": tokens / n_words,
            "chars_per_token": n_chars / tokens,
            "tokens_per_document": tokens / len(texts),
        })
        print(f"    mono {corpus:16s} {register:18s} {len(texts):6d} docs")

    flores_rows = []
    for variety, (label, description) in FLORES_VARIETIES.items():
        texts = flores[variety].tolist()
        flores_rows.append({
            "variety": variety,
            "register": label,
            "description": description,
            "sentences": len(texts),
            "words": sum(words(t) for t in texts),
            "chars": sum(chars(t) for t in texts),
            "tokenizer": spec["key"],
            "tokens": counter.count(texts),
        })
    print("    flores all varieties")

    parallel_rows = []
    for corpus, frame in opus.items():
        ar_per_doc = counter.counts(frame["ar"].tolist())
        en_per_doc = counter.counts(frame["en"].tolist())
        ratios = np.array([a / e for a, e in zip(ar_per_doc, en_per_doc) if e])
        parallel_rows.append({
            "corpus": corpus,
            "tokenizer": spec["key"],
            "documents": int(len(ratios)),
            "ar_tokens": int(sum(ar_per_doc)),
            "en_tokens": int(sum(en_per_doc)),
            "ratio_pooled": sum(ar_per_doc) / sum(en_per_doc),
            "ratio_median": float(np.median(ratios)),
            "ratio_p25": float(np.percentile(ratios, 25)),
            "ratio_p75": float(np.percentile(ratios, 75)),
        })
        print(f"    parallel {corpus}")

    ted = opus["ted2020"]
    stability_rows = []
    for seed in (SEED, SEED + 1, SEED + 2):
        sample = ted.sample(n=min(1500, len(ted)), random_state=seed)
        ar = counter.count(sample["ar"].tolist())
        en = counter.count(sample["en"].tolist())
        stability_rows.append({
            "sample_seed": seed,
            "documents": len(sample),
            "tokenizer": spec["key"],
            "ratio_pooled": ar / en,
        })

    del counter
    gc.collect()
    return {"mono": mono_rows, "flores": flores_rows,
            "parallel": parallel_rows, "stability": stability_rows}


def merge() -> dict:
    parts = sorted(PARTIAL.glob("*.json"))
    if not parts:
        raise SystemExit("no partial results, run --only first")
    payload = [json.loads(p.read_text(encoding="utf-8")) for p in parts]
    order = [t["key"] for t in TOKENIZERS]

    mono = pd.DataFrame([r for p in payload for r in p["mono"]])
    flores_table = pd.DataFrame([r for p in payload for r in p["flores"]])
    parallel = pd.DataFrame([r for p in payload for r in p["parallel"]])
    stability = pd.DataFrame([r for p in payload for r in p["stability"]])

    mono["tokenizer"] = pd.Categorical(mono["tokenizer"], order, ordered=True)
    flores_table["tokenizer"] = pd.Categorical(flores_table["tokenizer"], order, ordered=True)
    parallel["tokenizer"] = pd.Categorical(parallel["tokenizer"], order, ordered=True)

    msa = flores_table[flores_table.variety == "arb_Arab"].set_index("tokenizer")["tokens"]
    eng = flores_table[flores_table.variety == "eng_Latn"].set_index("tokenizer")["tokens"]
    flores_table["vs_msa"] = flores_table.apply(lambda r: r.tokens / msa[r.tokenizer], axis=1)
    flores_table["vs_english"] = flores_table.apply(lambda r: r.tokens / eng[r.tokenizer], axis=1)
    flores_table["tokens_per_word"] = flores_table["tokens"] / flores_table["words"]
    flores_table["chars_per_token"] = flores_table["chars"] / flores_table["tokens"]

    mono = mono.sort_values(["corpus", "register", "tokenizer"])
    flores_table = flores_table.sort_values(["variety", "tokenizer"])
    parallel = parallel.sort_values(["corpus", "tokenizer"])

    spread = stability.groupby("tokenizer")["ratio_pooled"].agg(["min", "max", "mean"]).reset_index()
    spread["spread_pct"] = (spread["max"] - spread["min"]) / spread["mean"] * 100

    mono.to_csv(PROCESSED / "tokens_by_register.csv", index=False)
    flores_table.to_csv(PROCESSED / "flores_by_variety.csv", index=False)
    parallel.to_csv(PROCESSED / "parallel_ar_en.csv", index=False)
    stability.to_csv(PROCESSED / "stability.csv", index=False)
    spread.to_csv(PROCESSED / "stability_spread.csv", index=False)

    corpus_stats = (
        pd.read_parquet(CACHE / "mono.parquet")
        .groupby(["corpus", "register", "domain"]).size().rename("documents").reset_index()
    )
    corpus_stats.to_csv(PROCESSED / "corpus_stats.csv", index=False)

    results = {
        "mono": json.loads(mono.to_json(orient="records")),
        "flores": json.loads(flores_table.to_json(orient="records")),
        "parallel": json.loads(parallel.to_json(orient="records")),
        "stability": json.loads(stability.to_json(orient="records")),
        "stability_spread": json.loads(spread.to_json(orient="records")),
        "corpus_stats": json.loads(corpus_stats.to_json(orient="records")),
        "flores_sentences": int(len(pd.read_parquet(CACHE / "flores.parquet"))),
        "seed": SEED,
        "tokenizers": [{k: v for k, v in t.items() if k != "model"} for t in TOKENIZERS],
    }
    (PROCESSED / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"merged {len(parts)} tokenizers into data/processed/results.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma separated tokenizer keys")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    PARTIAL.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge()
        return
    keys = args.only.split(",") if args.only else [t["key"] for t in TOKENIZERS]
    for spec in TOKENIZERS:
        if spec["key"] not in keys:
            continue
        result = run_one(spec)
        (PARTIAL / f"{spec['key']}.json").write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8"
        )
        print(f"    wrote partial/{spec['key']}.json")


if __name__ == "__main__":
    main()
