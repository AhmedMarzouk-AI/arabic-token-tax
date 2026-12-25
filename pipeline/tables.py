"""Render README.md from README.template.md and data/processed/results.json.

Every number in the README is inserted here, from the measurement, so the prose
can be checked against the data and re-rendered with `make readme`.
"""

from __future__ import annotations

import json
from statistics import median

from .config import PROCESSED, ROOT

EXAMPLE_USD_PER_MTOK = 2.50

GENERAL = ["o200k", "cl100k", "llama3", "qwen25", "gemma2", "mistral", "smollm2", "bloom", "nllb", "mt5"]
ARABIC_VOCAB = ["arabert", "marbert", "camelbert", "asafaya", "aragpt2"]


def _load() -> dict:
    return json.loads((PROCESSED / "results.json").read_text(encoding="utf-8"))


def _label(results: dict) -> dict:
    return {t["key"]: t["label"] for t in results["tokenizers"]}


def _parallel_table(results: dict) -> str:
    labels = _label(results)
    rows = {}
    for row in results["parallel"]:
        rows.setdefault(row["tokenizer"], {})[row["corpus"]] = row
    lines = ["| Tokenizer | Tatoeba (everyday) | TED2020 (spoken) | Wikipedia |",
             "|---|---:|---:|---:|"]
    for key, corpus in rows.items():
        lines.append(
            f"| {labels.get(key, key)} | {corpus['tatoeba']['ratio_pooled']:.2f}x | "
            f"{corpus['ted2020']['ratio_pooled']:.2f}x | {corpus['wikipedia']['ratio_pooled']:.2f}x |"
        )
    return "\n".join(lines)


def _flores_table(results: dict) -> str:
    import pandas as pd

    cache = pd.read_parquet(PROCESSED / "cache" / "flores.parquet")
    identical = {
        code: int((cache[code] == cache["arb_Arab"]).sum())
        for code in cache.columns if code != "doc_id"
    }
    by_variety: dict[str, list] = {}
    meta = {}
    for row in results["flores"]:
        by_variety.setdefault(row["register"], []).append(row["vs_msa"])
        meta[row["register"]] = row
    lines = ["| Variety | FLORES code | Tokens vs MSA (median) | Range across 15 tokenizers | Sentences identical to MSA |",
             "|---|---|---:|---:|---:|"]
    order = ["English", "MSA", "Egyptian", "Gulf (Najdi)", "Levantine (N)", "Levantine (S)",
             "Maghrebi (MA)", "Maghrebi (TN)", "Yemeni"]
    for name in order:
        if name not in by_variety:
            continue
        values = by_variety[name]
        code = meta[name]["variety"]
        same = identical.get(code, 0)
        lines.append(
            f"| {name} | `{code}` | {median(values):.2f}x | "
            f"{min(values):.2f}x to {max(values):.2f}x | {same:,} of {len(cache):,} |"
        )
    return "\n".join(lines)


def _register_table(results: dict) -> str:
    by_group: dict[tuple, dict] = {}
    for row in results["mono"]:
        by_group.setdefault((row["corpus"], row["register"]), {})[row["tokenizer"]] = row
    lines = ["| Corpus | Register | Documents | Words | Tokens per word (median of 15) | Range |",
             "|---|---|---:|---:|---:|---:|"]
    for (corpus, register), per_tokenizer in by_group.items():
        values = [r["tokens_per_word"] for r in per_tokenizer.values()]
        documents = next(iter(per_tokenizer.values()))["documents"]
        words = next(iter(per_tokenizer.values()))["words"]
        lines.append(
            f"| {corpus} | {register} | {documents:,} | {words:,} | {median(values):.2f} | "
            f"{min(values):.2f} to {max(values):.2f} |"
        )
    return "\n".join(lines)


def _cost_table(results: dict) -> str:
    labels = _label(results)
    per_word = {}
    for row in results["mono"]:
        if row["corpus"] == "ted2020":
            per_word[row["tokenizer"]] = row["tokens_per_word"]
    lines = [f"| Tokenizer | Tokens per word | Tokens for 1M words | Cost at ${EXAMPLE_USD_PER_MTOK:.2f}/Mtok |",
             "|---|---:|---:|---:|"]
    for key, value in sorted(per_word.items(), key=lambda kv: kv[1]):
        tokens = value * 1_000_000
        lines.append(
            f"| {labels.get(key, key)} | {value:.2f} | {tokens:,.0f} | "
            f"${tokens / 1_000_000 * EXAMPLE_USD_PER_MTOK:,.2f} |"
        )
    return "\n".join(lines)


def _stats(results: dict) -> dict:
    import pandas as pd

    cache = pd.read_parquet(PROCESSED / "cache" / "flores.parquet")
    najdi_identical = int((cache["ars_Arab"] == cache["arb_Arab"]).sum())
    parallel = {r["tokenizer"]: r for r in results["parallel"] if r["corpus"] == "ted2020"}
    flores = {}
    for row in results["flores"]:
        flores.setdefault(row["register"], []).append(row["vs_msa"])
    general = [parallel[k]["ratio_pooled"] for k in GENERAL if k in parallel]
    stability = results["stability_spread"]
    return {
        "cl100k_ted": parallel["cl100k"]["ratio_pooled"],
        "o200k_ted": parallel["o200k"]["ratio_pooled"],
        "smollm_ted": parallel["smollm2"]["ratio_pooled"],
        "mistral_ted": parallel["mistral"]["ratio_pooled"],
        "gemma_ted": parallel["gemma2"]["ratio_pooled"],
        "bloom_ted": parallel["bloom"]["ratio_pooled"],
        "general_max": max(general),
        "general_min": min(general),
        "general_spread": max(general) / min(general),
        "egyptian_vs_msa": median(flores["Egyptian"]),
        "gulf_vs_msa": median(flores["Gulf (Najdi)"]),
        "levantine_vs_msa": median(flores["Levantine (N)"] + flores["Levantine (S)"]),
        "maghrebi_vs_msa": median(flores["Maghrebi (MA)"] + flores["Maghrebi (TN)"]),
        "yemeni_vs_msa": median(flores["Yemeni"]),
        "worst_variety": max(
            ((name, median(v)) for name, v in flores.items()
             if name not in ("MSA", "English", "Gulf (Najdi)")),
            key=lambda kv: kv[1],
        ),
        "max_stability_spread": max(r["spread_pct"] for r in stability),        "flores_sentences": results["flores_sentences"],
        "mono_documents": sum(r["documents"] for r in results["mono"]) // len(results["tokenizers"]),
        "mono_slices": len(results["mono"]) // len(results["tokenizers"]),
        "dialect_documents": sum(
            r["documents"] for r in results["mono"] if r["corpus"] == "dialect-corpus"
        ) // len(results["tokenizers"]),
        "tpw": {
            (r["corpus"], r["register"]): r["tokens_per_word"]
            for r in results["mono"] if r["tokenizer"] == "o200k"
        },
        "najdi_identical": najdi_identical,
        "cl100k_vs_o200k": parallel["cl100k"]["ratio_pooled"] / parallel["o200k"]["ratio_pooled"],
    }


def render() -> str:
    results = _load()
    stats = _stats(results)
    template = (ROOT / "README.template.md").read_text(encoding="utf-8")
    replacements = {
        "{{CL100K_TED}}": f"{stats['cl100k_ted']:.2f}",
        "{{O200K_TED}}": f"{stats['o200k_ted']:.2f}",
        "{{CL100K_VS_O200K}}": f"{stats['cl100k_vs_o200k']:.1f}",
        "{{SMOLLM_TED}}": f"{stats['smollm_ted']:.2f}",
        "{{MISTRAL_TED}}": f"{stats['mistral_ted']:.2f}",
        "{{GEMMA_TED}}": f"{stats['gemma_ted']:.2f}",
        "{{BLOOM_TED}}": f"{stats['bloom_ted']:.2f}",
        "{{GENERAL_SPREAD}}": f"{stats['general_spread']:.1f}",
        "{{EGYPTIAN_VS_MSA}}": f"{stats['egyptian_vs_msa']:.2f}",
        "{{GULF_VS_MSA}}": f"{stats['gulf_vs_msa']:.2f}",
        "{{LEVANTINE_VS_MSA}}": f"{stats['levantine_vs_msa']:.2f}",
        "{{MAGHREBI_VS_MSA}}": f"{stats['maghrebi_vs_msa']:.2f}",
        "{{YEMENI_VS_MSA}}": f"{stats['yemeni_vs_msa']:.2f}",
        "{{NAJDI_IDENTICAL}}": f"{stats['najdi_identical']:,}",
        "{{WORST_VARIETY_NAME}}": stats["worst_variety"][0],
        "{{WORST_VARIETY_VALUE}}": f"{stats['worst_variety'][1]:.2f}",
        "{{MAX_STABILITY}}": f"{stats['max_stability_spread']:.1f}",
        "{{MONO_DOCS}}": f"{stats['mono_documents']:,}",
        "{{MONO_SLICES}}": f"{stats['mono_slices']}",
        "{{DIALECT_DOCS}}": f"{stats['dialect_documents']:,}",
        "{{GULF_TPW}}": f"{stats['tpw'][('dialect-corpus', 'Gulf')]:.2f}",
        "{{EGY_TPW}}": f"{stats['tpw'][('dialect-corpus', 'Egyptian')]:.2f}",
        "{{IRAQI_TPW}}": f"{stats['tpw'][('dialect-corpus', 'Iraqi')]:.2f}",
        "{{MSA_TPW}}": f"{stats['tpw'][('tatoeba', 'MSA (everyday)')]:.2f}",
        "{{FLORES_SENTENCES}}": f"{stats['flores_sentences']:,}",
        "{{TABLE_PARALLEL}}": _parallel_table(results),
        "{{TABLE_FLORES}}": _flores_table(results),
        "{{TABLE_REGISTER}}": _register_table(results),
        "{{TABLE_COST}}": _cost_table(results),
        "{{EXAMPLE_RATE}}": f"{EXAMPLE_USD_PER_MTOK:.2f}",
    }
    for key, value in replacements.items():
        template = template.replace(key, value)
    (ROOT / "README.md").write_text(template, encoding="utf-8")
    print("rendered README.md")
    return template


if __name__ == "__main__":
    render()
