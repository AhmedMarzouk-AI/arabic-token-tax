"""Unit tests that run in seconds: no network, no large tokenizer downloads.

They check the definitions the report depends on (what a word is, what a
character is), the ratio arithmetic, and that the processed tables agree with
each other.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from pipeline.config import FLORES_VARIETIES, PROCESSED, TOKENIZERS
from pipeline.tokenizers import chars, words

ARABIC = "الطقس النهاردة حلو جداً في طنطا، وأنا رايح الجامعة الصبح."


def test_words_counts_whitespace_chunks_with_letters():
    assert words("hello world") == 2
    assert words("hello, world!") == 2
    assert words("   ") == 0
    assert words("") == 0
    # Arabic punctuation glued to a word must not create a second word
    assert words("الطقس حلو، جدا.") == 3


def test_words_ignores_pure_punctuation_chunks():
    assert words("--- ... !!!") == 0
    assert words("word --- word") == 2


def test_chars_ignores_whitespace():
    assert chars("a b\nc") == 3
    assert chars(ARABIC) == len(ARABIC.replace(" ", ""))


def test_tiktoken_counter_counts_and_is_consistent():
    from pipeline.tokenizers import Counter

    spec = {"key": "cl100k", "kind": "tiktoken", "model": "cl100k_base", "label": "test"}
    counter = Counter(spec)
    assert counter.count(["hello world"]) == 2
    assert counter.count([ARABIC]) > 0
    assert counter.count([ARABIC, ARABIC]) == 2 * counter.count([ARABIC])
    assert counter.counts([ARABIC, ""])[1] == 0


def test_every_tokenizer_is_declared_once():
    keys = [t["key"] for t in TOKENIZERS]
    assert len(keys) == len(set(keys))
    assert len(keys) >= 15


@pytest.fixture(scope="module")
def results():
    path = PROCESSED / "results.json"
    if not path.exists():
        pytest.skip("run `make merge` first")
    return json.loads(path.read_text(encoding="utf-8"))


def test_flores_covers_every_variety_for_every_tokenizer(results):
    expected = len(FLORES_VARIETIES) * len(TOKENIZERS)
    assert len(results["flores"]) == expected
    assert results["flores_sentences"] == 1012


def test_msa_ratio_is_one(results):
    msa = [r for r in results["flores"] if r["variety"] == "arb_Arab"]
    assert msa and all(abs(r["vs_msa"] - 1.0) < 1e-9 for r in msa)


def test_english_is_cheaper_than_msa_for_general_tokenizers(results):
    rows = {r["tokenizer"]: r for r in results["flores"] if r["variety"] == "eng_Latn"}
    for key in ("o200k", "cl100k", "llama3", "qwen25", "gemma2", "mistral"):
        assert rows[key]["vs_msa"] < 1.0, key
        assert rows[key]["vs_english"] == pytest.approx(1.0), key


def test_parallel_table_arithmetic(results):
    for row in results["parallel"]:
        assert row["ratio_pooled"] == pytest.approx(row["ar_tokens"] / row["en_tokens"], rel=1e-9)
        assert row["ratio_p25"] <= row["ratio_median"] <= row["ratio_p75"]


def test_register_table_has_every_tokenizer_per_slice(results):
    frame = pd.DataFrame(results["mono"])
    counts = frame.groupby(["corpus", "register"]).size()
    assert set(counts.unique()) == {len(TOKENIZERS)}
    assert (frame["tokens_per_word"] > 0).all()


def test_stability_spread_is_small(results):
    worst = max(r["spread_pct"] for r in results["stability_spread"])
    assert worst < 5.0


def test_cli_runs_on_a_temp_file(tmp_path, capsys):
    from pipeline.cli import main

    path = tmp_path / "ar.txt"
    path.write_text(ARABIC, encoding="utf-8")
    assert main(["price", str(path), "--tokenizer", "cl100k"]) == 0
    out = capsys.readouterr().out
    assert "tokens" in out and "tokens / word" in out


def test_cli_compare_reports_a_ratio(tmp_path, capsys):
    from pipeline.cli import main

    ar = tmp_path / "ar.txt"
    en = tmp_path / "en.txt"
    ar.write_text(ARABIC, encoding="utf-8")
    en.write_text("The weather is lovely today in Tanta.", encoding="utf-8")
    assert main(["compare", str(ar), str(en), "--tokenizer", "cl100k"]) == 0
    assert "ratio" in capsys.readouterr().out


def test_counts_match_published_column():
    """The dialect corpus ships its own cl100k token count per row.

    Reproducing it exactly is the end-to-end check on the counting pipeline.
    """
    from pipeline.config import RAW

    path = RAW / "dialect" / "train-00000-of-00001.parquet"
    if not path.exists():
        pytest.skip("run `make data` first")
    from pipeline.tokenizers import Counter

    frame = pd.read_parquet(path, columns=["text", "tokens"]).head(1000)
    counter = Counter({"key": "cl100k", "kind": "tiktoken", "model": "cl100k_base", "label": "t"})
    mine = counter.counts(frame["text"].tolist())
    assert mine == frame["tokens"].tolist()
