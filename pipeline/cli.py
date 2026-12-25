"""ttax: count what a text file costs in tokens, and what it would cost in dollars.

    ttax price article.txt --tokenizer o200k --usd-per-mtok 2.50
    ttax matrix article.txt
    ttax compare arabic.txt english.txt

`compare` is the honest one: give it the same content in Arabic and in English
and it prints the measured multiplier for your own text, not a benchmark average.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import TOKENIZERS
from .tokenizers import Counter, chars, words

DEFAULT_KEYS = ["o200k", "cl100k", "llama3", "qwen25", "gemma2", "mistral"]

SPECS = {t["key"]: t for t in TOKENIZERS}


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _stats(counter: Counter, text: str) -> dict:
    tokens = counter.count([text])
    n_words = words(text) or 1
    n_chars = chars(text) or 1
    return {
        "tokenizer": counter.key,
        "label": counter.label,
        "vocab_size": counter.vocab_size,
        "tokens": tokens,
        "words": n_words,
        "chars": n_chars,
        "tokens_per_word": round(tokens / n_words, 3),
        "chars_per_token": round(n_chars / tokens, 3),
    }


def cmd_price(args) -> int:
    text = _read(args.file)
    counter = Counter(SPECS[args.tokenizer])
    stats = _stats(counter, text)
    if args.usd_per_mtok:
        stats["usd_per_mtok"] = args.usd_per_mtok
        stats["usd"] = round(stats["tokens"] / 1_000_000 * args.usd_per_mtok, 4)
    if args.json:
        print(json.dumps(stats, indent=2))
        return 0
    print(f"{args.file}  ({stats['chars']:,} characters, {stats['words']:,} words)")
    print(f"  tokenizer      {stats['label']}  (vocab {stats['vocab_size']:,})")
    print(f"  tokens         {stats['tokens']:,}")
    print(f"  tokens / word  {stats['tokens_per_word']}")
    print(f"  chars / token  {stats['chars_per_token']}")
    if args.usd_per_mtok:
        print(f"  cost           ${stats['usd']:.4f} at ${args.usd_per_mtok}/million tokens")
    return 0


def cmd_matrix(args) -> int:
    text = _read(args.file)
    keys = [t["key"] for t in TOKENIZERS] if args.all else DEFAULT_KEYS
    rows = []
    for key in keys:
        counter = Counter(SPECS[key])
        rows.append(_stats(counter, text))
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print(f"{args.file}  ({rows[0]['chars']:,} characters, {rows[0]['words']:,} words)")
    print(f"  {'tokenizer':12s} {'tokens':>9s} {'tok/word':>9s} {'char/tok':>9s}")
    for row in rows:
        print(f"  {row['tokenizer']:12s} {row['tokens']:9,} {row['tokens_per_word']:9.2f} {row['chars_per_token']:9.2f}")
    best, worst = min(rows, key=lambda r: r["tokens"]), max(rows, key=lambda r: r["tokens"])
    if best["tokens"]:
        print(f"\n  cheapest {best['tokenizer']}, most expensive {worst['tokenizer']}: "
              f"{worst['tokens']/best['tokens']:.2f}x more tokens for the same text")
    return 0


def cmd_compare(args) -> int:
    ar_text, en_text = _read(args.arabic), _read(args.english)
    keys = [args.tokenizer] if args.tokenizer else DEFAULT_KEYS
    rows = []
    for key in keys:
        counter = Counter(SPECS[key])
        ar = counter.count([ar_text])
        en = counter.count([en_text])
        rows.append({
            "tokenizer": key,
            "label": SPECS[key]["label"],
            "arabic_tokens": ar,
            "english_tokens": en,
            "ratio": round(ar / en, 3) if en else None,
        })
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print(f"same content, Arabic vs English ({args.arabic} vs {args.english})")
    print(f"  {'tokenizer':12s} {'arabic':>9s} {'english':>9s} {'ratio':>7s}")
    for row in rows:
        print(f"  {row['tokenizer']:12s} {row['arabic_tokens']:9,} {row['english_tokens']:9,} {row['ratio']:7.2f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttax", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("price", help="tokens and cost for one tokenizer")
    p.add_argument("file")
    p.add_argument("--tokenizer", default="o200k", choices=sorted(SPECS))
    p.add_argument("--usd-per-mtok", type=float, default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_price)

    m = sub.add_parser("matrix", help="every tokenizer, one file")
    m.add_argument("file")
    m.add_argument("--all", action="store_true", help="all 15 tokenizers, not just the default six")
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_matrix)

    c = sub.add_parser("compare", help="the same content in Arabic and English")
    c.add_argument("arabic")
    c.add_argument("english")
    c.add_argument("--tokenizer", default=None, choices=sorted(SPECS))
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
