"""Sources, tokenizers and labels for the Arabic Token Tax benchmark.

Every number in the README comes from `make all`, which reads the files listed
here. Nothing is typed by hand.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# --------------------------------------------------------------------------
# Sources. `subdir` keeps every archive in its own folder because the OPUS
# archives all unpack to ar-en.txt.zip.
# --------------------------------------------------------------------------
SOURCES = {
    "flores_pairs": {
        "url": "https://huggingface.co/datasets/bri25yu/flores200_devtest_translation_pairs/resolve/main/data/devtest-00000-of-00036-cc8a0cb14d0d2fbd.parquet",
        "subdir": "flores",
        "filename": "flores200_devtest_pairs_shard0.parquet",
        "note": "FLORES-200 devtest translation pairs, shard 0 of 36 (ungated mirror).",
    },
    "tatoeba": {
        "url": "https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/moses/ar-en.txt.zip",
        "subdir": "tatoeba",
        "filename": "ar-en.txt.zip",
        "note": "OPUS Tatoeba ar-en, everyday short sentences.",
    },
    "ted2020": {
        "url": "https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/ar-en.txt.zip",
        "subdir": "ted2020",
        "filename": "ar-en.txt.zip",
        "note": "OPUS TED2020 ar-en, spoken-register talks with transcripts.",
    },
    "wikipedia": {
        "url": "https://object.pouta.csc.fi/OPUS-Wikipedia/v1.0/moses/ar-en.txt.zip",
        "subdir": "wikipedia",
        "filename": "ar-en.txt.zip",
        "note": "OPUS Wikipedia ar-en, encyclopedic prose.",
    },
    "dialect_corpus": {
        "url": "https://huggingface.co/datasets/dataflare/arabic-dialect-corpus/resolve/main/data/train-00000-of-00001.parquet",
        "subdir": "dialect",
        "filename": "train-00000-of-00001.parquet",
        "note": "dataflare/arabic-dialect-corpus, dialect-labelled utterances.",
    },
    "egyptian": {
        "url": "https://huggingface.co/datasets/Prickly-Labs/1.9M-Egyptian-Corpus/resolve/main/data/train-00000-of-00003.parquet",
        "subdir": "egyptian",
        "filename": "train-00000-of-00003.parquet",
        "note": "Prickly-Labs 1.9M Egyptian Corpus, part 1 of 3.",
    },
}

# --------------------------------------------------------------------------
# Tokenizers. `kind` is "hf" (transformers AutoTokenizer) or "tiktoken".
# --------------------------------------------------------------------------
TOKENIZERS = [
    {"key": "o200k", "kind": "tiktoken", "model": "o200k_base", "label": "GPT-4o (o200k_base)"},
    {"key": "cl100k", "kind": "tiktoken", "model": "cl100k_base", "label": "GPT-4 / GPT-3.5 (cl100k_base)"},
    {"key": "llama3", "kind": "hf", "model": "NousResearch/Meta-Llama-3-8B", "label": "Llama 3 (128k)"},
    {"key": "qwen25", "kind": "hf", "model": "Qwen/Qwen2.5-7B-Instruct", "label": "Qwen2.5"},
    {"key": "gemma2", "kind": "hf", "model": "unsloth/gemma-2-2b", "label": "Gemma 2"},
    {"key": "mistral", "kind": "hf", "model": "mistralai/Mistral-Nemo-Base-2407", "label": "Mistral NeMo"},
    {"key": "smollm2", "kind": "hf", "model": "HuggingFaceTB/SmolLM2-1.7B", "label": "SmolLM2"},
    {"key": "bloom", "kind": "hf", "model": "bigscience/bloom-560m", "label": "BLOOM"},
    {"key": "nllb", "kind": "hf", "model": "facebook/nllb-200-distilled-600M", "label": "NLLB-200 (SentencePiece)"},
    {"key": "mt5", "kind": "hf", "model": "google/mt5-small", "label": "mT5 (SentencePiece)"},
    {"key": "aragpt2", "kind": "hf", "model": "aubmindlab/aragpt2-base", "label": "AraGPT2 (BPE)"},
    {"key": "arabert", "kind": "hf", "model": "aubmindlab/bert-base-arabertv02", "label": "AraBERT v02 (WordPiece)"},
    {"key": "marbert", "kind": "hf", "model": "UBC-NLP/MARBERT", "label": "MARBERT (WordPiece)"},
    {"key": "camelbert", "kind": "hf", "model": "CAMeL-Lab/bert-base-arabic-camelbert-mix", "label": "CAMeL-BERT mix (WordPiece)"},
    {"key": "asafaya", "kind": "hf", "model": "asafaya/bert-base-arabic", "label": "bert-base-arabic (WordPiece)"},
]

# --------------------------------------------------------------------------
# FLORES-200 varieties. FLORES-200 has no Gulf Arabic code (afb), so Najdi
# (ars_Arab) stands in for Gulf and is labelled as such everywhere.
# --------------------------------------------------------------------------
FLORES_VARIETIES = {
    "eng_Latn": ("English", "English"),
    "arb_Arab": ("MSA", "Modern Standard Arabic"),
    "arz_Arab": ("Egyptian", "Egyptian Arabic"),
    "ars_Arab": ("Gulf (Najdi)", "Najdi Arabic, the closest FLORES-200 code to Gulf"),
    "apc_Arab": ("Levantine (N)", "North Levantine Arabic"),
    "ajp_Arab": ("Levantine (S)", "South Levantine Arabic"),
    "ary_Arab": ("Maghrebi (MA)", "Moroccan Arabic"),
    "aeb_Arab": ("Maghrebi (TN)", "Tunisian Arabic"),
    "acq_Arab": ("Yemeni", "Ta'izzi-Adeni Arabic"),
}

# dataflare dialect labels -> the register name used in the tables.
DIALECT_LABELS = {
    "Khaleeji": "Gulf",
    "Masri": "Egyptian",
    "Levantine": "Levantine",
    "Maghrebi": "Maghrebi",
    "Iraqi": "Iraqi",
    "Yemeni": "Yemeni",
    "Sudanese": "Sudanese",
}

SEED = 42

# Sample sizes. Small enough to run on one core, large enough that the
# ratios do not move when the sample is redrawn (checked by `make stability`).
SAMPLE = {
    "ted2020": 5000,
    "wikipedia": 5000,
    "tatoeba": 20000,
    "dialect_per_label": 5000,
    "egyptian": 20000,
}
