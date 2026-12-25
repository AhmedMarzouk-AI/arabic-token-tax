"""Load tokenizers and count tokens, without torch and without truncation.

Two families:

* tiktoken encodings (the OpenAI BPE tokenizers),
* Hugging Face tokenizers, loaded through AutoTokenizer.

Every tokenizer is asked for the token count of the exact string it would
receive at inference time. No normalisation, no truncation, no special tokens.
"""

from __future__ import annotations

import re

from .config import TOKENIZERS

WORD_RE = re.compile(r"[^\s]+")
LETTER_OR_DIGIT = re.compile(r"[0-9A-Za-z\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")


def words(text: str) -> int:
    """Whitespace chunks that contain at least one letter or digit.

    Arabic punctuation such as ، and ؟ is often glued to the word, so a plain
    whitespace split overcounts on clean text and undercounts on nothing. This
    definition is the one used everywhere in the report.
    """
    return sum(1 for chunk in WORD_RE.findall(text) if LETTER_OR_DIGIT.search(chunk))


def chars(text: str) -> int:
    """Non-whitespace characters."""
    return sum(1 for ch in text if not ch.isspace())


class Counter:
    def __init__(self, spec: dict):
        self.spec = spec
        self.key = spec["key"]
        self.label = spec["label"]
        self.kind = spec["kind"]
        if self.kind == "tiktoken":
            import tiktoken

            self._encoder = tiktoken.get_encoding(spec["model"])
            self.vocab_size = self._encoder.n_vocab
        else:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(spec["model"])
            self.vocab_size = len(self._tokenizer)

    def counts(self, texts: list[str], batch_size: int = 500) -> list[int]:
        """Token count per text, in the same order."""
        out: list[int] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            if self.kind == "tiktoken":
                out.extend(len(ids) for ids in self._encoder.encode_batch(batch))
            else:
                encoded = self._tokenizer(
                    batch, add_special_tokens=False, truncation=False, verbose=False
                )
                out.extend(len(ids) for ids in encoded["input_ids"])
        return out

    def count(self, texts: list[str], batch_size: int = 500) -> int:
        return sum(self.counts(texts, batch_size))


def load_all() -> list[Counter]:
    counters = []
    for spec in TOKENIZERS:
        counters.append(Counter(spec))
        print(f"  loaded {spec['key']:10s} vocab {counters[-1].vocab_size:>7,}  {spec['label']}")
    return counters
