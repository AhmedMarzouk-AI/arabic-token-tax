# Arabic Token Tax

**The same Arabic text costs 2.68x the tokens of its English translation in GPT-4's tokenizer, and 1.25x in GPT-4o's. Egyptian, Levantine, Maghrebi and Yemeni all land within 10% of Modern Standard Arabic, so the tax is the tokenizer, not the dialect.**

Every model bills and limits you by tokens, not by words. Arabic pays more per sentence than English, and the size of that tax is a property of the tokenizer, not of the language. This repository measures it: 15 tokenizers, 1,012 professionally translated sentences in nine varieties, and 67,311 documents of real Arabic text across 11 corpus-and-register slices.

Nothing here is estimated. Every number in this README is rendered from `data/processed/results.json` by `make readme`, and that file is written by `make measure`.

## The four findings

**1. The tax is the tokenizer, and it varies by 3.4x.** On 5,000 aligned TED2020 documents, Arabic costs 3.54x the tokens of the English translation on SmolLM2's tokenizer, 2.68x on GPT-4's, 1.25x on GPT-4o's, and 1.04x on BLOOM's. Same Arabic, same English, same documents. Choosing a tokenizer moves your Arabic bill by more than a factor of three.

**2. The newest OpenAI tokenizer closed most of the gap.** cl100k_base (GPT-4) charges 2.1x what o200k_base (GPT-4o) charges for the same Arabic text. If your cost model was built on GPT-4-era token counts, it overstates Arabic by roughly a factor of two.

**3. Dialect is not the tax.** On 1,012 sentences that exist in nine varieties of the same content, Egyptian costs 1.00x MSA, Levantine 0.96x, Maghrebi 1.03x, and Yemeni 1.00x. The largest gap for any tokenizer in the whole set is Maghrebi (MA) at 1.05x. Real dialect text agrees: tokens per word is 1.84 for Egyptian and 1.78 for Gulf against 2.04 for everyday MSA. The assumption that dialectal Arabic costs meaningfully more tokens than MSA does not survive measurement.

**4. Arabic-specific vocabularies invert the ratio.** AraBERT, MARBERT, CAMeL-BERT and bert-base-arabic all score below 1.0x against English, because their vocabularies are Arabic-heavy and they pay the cost on the English side instead. That is the same finding from the other direction: what you are measuring is vocabulary coverage, not language.

## Which tokenizer should you serve Arabic on

If you are picking a general-purpose model to serve Arabic, pick it on its tokenizer as well as its quality, because the price difference is a factor of three:

- **Serve Arabic on GPT-4o's o200k_base** if you are on OpenAI. It costs 1.25x English for the same content, against 2.68x on GPT-4's cl100k_base. Moving from the older tokenizer to the newer one halves the Arabic bill for identical text.
- **BLOOM and Mistral NeMo are the cheapest general-purpose tokenizers measured here**, at 1.04x and 1.13x, with Gemma 2 at 1.30x.
- **Do not serve Arabic on cl100k_base or SmolLM2's tokenizer.** They charge 2.68x and 3.54x what English costs, and no amount of prompt trimming fixes a tokenizer.
- **If you control the model, an Arabic-heavy vocabulary wins outright**: AraBERT and CAMeL-BERT tokenizers cost less for Arabic than for the English translation of the same text. The catch is that these are encoders, not chat models, so this is an argument for an Arabic vocabulary, not for these four checkpoints.

This is a billing argument, not a quality one. A tokenizer that is cheap on Arabic can still be worse at Arabic, and the tables above say nothing about accuracy.

## The tables

### 1. Arabic against English on the same documents

Ratio of Arabic tokens to English tokens, pooled over the corpus. 1.00x would mean Arabic and English cost the same.

| Tokenizer | Tatoeba (everyday) | TED2020 (spoken) | Wikipedia |
|---|---:|---:|---:|
| GPT-4o (o200k_base) | 1.31x | 1.25x | 1.20x |
| GPT-4 / GPT-3.5 (cl100k_base) | 2.47x | 2.68x | 2.25x |
| Llama 3 (128k) | 1.46x | 1.47x | 1.36x |
| Qwen2.5 | 1.43x | 1.42x | 1.33x |
| Gemma 2 | 1.33x | 1.30x | 1.27x |
| Mistral NeMo | 1.16x | 1.13x | 1.11x |
| SmolLM2 | 3.23x | 3.54x | 2.79x |
| BLOOM | 1.07x | 1.04x | 1.06x |
| NLLB-200 (SentencePiece) | 1.21x | 1.19x | 1.25x |
| mT5 (SentencePiece) | 1.26x | 1.23x | 1.22x |
| AraGPT2 (BPE) | 0.67x | 0.58x | 0.67x |
| AraBERT v02 (WordPiece) | 0.41x | 0.39x | 0.55x |
| MARBERT (WordPiece) | 0.61x | 0.59x | 0.69x |
| CAMeL-BERT mix (WordPiece) | 0.45x | 0.45x | 0.60x |
| bert-base-arabic (WordPiece) | 0.55x | 0.53x | 0.66x |

### 2. The same 1,012 sentences in nine varieties

FLORES-200 devtest, translated by professionals from the same source sentences. Each row is the ratio to MSA for that tokenizer, then the median and range across all 15. The last column is the honesty check: a variety whose sentences are mostly identical to the MSA version cannot tell you anything about that variety. Najdi, the only FLORES code close to Gulf Arabic, is 695 of 1,012 sentences identical to MSA, so Gulf is measured on real Khaleeji utterances in the table below instead.

| Variety | FLORES code | Tokens vs MSA (median) | Range across 15 tokenizers | Sentences identical to MSA |
|---|---|---:|---:|---:|
| English | `eng_Latn` | 0.75x | 0.25x to 2.54x | 0 of 1,012 |
| MSA | `arb_Arab` | 1.00x | 1.00x to 1.00x | 1,012 of 1,012 |
| Egyptian | `arz_Arab` | 1.00x | 0.94x to 1.08x | 1 of 1,012 |
| Gulf (Najdi) | `ars_Arab` | 1.00x | 1.00x to 1.00x | 695 of 1,012 |
| Levantine (N) | `apc_Arab` | 0.97x | 0.90x to 1.01x | 1 of 1,012 |
| Levantine (S) | `ajp_Arab` | 0.96x | 0.90x to 1.04x | 3 of 1,012 |
| Maghrebi (MA) | `ary_Arab` | 1.05x | 0.96x to 1.17x | 8 of 1,012 |
| Maghrebi (TN) | `aeb_Arab` | 1.01x | 0.95x to 1.06x | 19 of 1,012 |
| Yemeni | `acq_Arab` | 1.00x | 0.98x to 1.02x | 58 of 1,012 |

### 3. Real text, by register

Documents measured per corpus, and tokens per word for each. Tokens per word is the honest cross-corpus number: it does not need parallel data, and it survives corpora of different lengths.

| Corpus | Register | Documents | Words | Tokens per word (median of 15) | Range |
|---|---|---:|---:|---:|---:|
| dialect-corpus | Egyptian | 5,000 | 150,841 | 1.84 | 1.19 to 4.88 |
| dialect-corpus | Gulf | 5,000 | 108,960 | 1.78 | 1.18 to 4.98 |
| dialect-corpus | Iraqi | 4,769 | 203,571 | 1.99 | 1.33 to 5.19 |
| dialect-corpus | Levantine | 2,025 | 77,947 | 1.81 | 1.19 to 4.92 |
| dialect-corpus | Maghrebi | 319 | 13,533 | 1.82 | 1.19 to 5.02 |
| dialect-corpus | Sudanese | 19 | 912 | 1.99 | 1.32 to 5.25 |
| dialect-corpus | Yemeni | 179 | 7,699 | 1.75 | 1.15 to 5.00 |
| egyptian-1.9m | Egyptian | 20,000 | 1,360,535 | 1.93 | 1.27 to 5.22 |
| tatoeba | MSA (everyday) | 20,000 | 100,265 | 2.04 | 1.31 to 5.22 |
| ted2020 | MSA (spoken) | 5,000 | 68,549 | 1.85 | 1.29 to 5.42 |
| wikipedia | MSA | 5,000 | 83,811 | 1.91 | 1.64 to 4.85 |

### 4. What it costs

Tokens needed for one million words of Arabic text, using the TED2020 tokens-per-word figure, at an example rate of $2.50 per million tokens. The rate is a placeholder: pass your own with `--usd-per-mtok`.

| Tokenizer | Tokens per word | Tokens for 1M words | Cost at $2.50/Mtok |
|---|---:|---:|---:|
| MARBERT (WordPiece) | 1.29 | 1,289,618 | $3.22 |
| AraBERT v02 (WordPiece) | 1.31 | 1,305,723 | $3.26 |
| bert-base-arabic (WordPiece) | 1.39 | 1,393,791 | $3.48 |
| CAMeL-BERT mix (WordPiece) | 1.43 | 1,428,307 | $3.57 |
| AraGPT2 (BPE) | 1.54 | 1,540,270 | $3.85 |
| BLOOM | 1.55 | 1,552,729 | $3.88 |
| Mistral NeMo | 1.74 | 1,735,109 | $4.34 |
| GPT-4o (o200k_base) | 1.85 | 1,851,172 | $4.63 |
| NLLB-200 (SentencePiece) | 2.00 | 1,999,387 | $5.00 |
| Gemma 2 | 2.00 | 2,001,882 | $5.00 |
| Qwen2.5 | 2.17 | 2,174,941 | $5.44 |
| Llama 3 (128k) | 2.24 | 2,235,963 | $5.59 |
| mT5 (SentencePiece) | 2.30 | 2,302,907 | $5.76 |
| GPT-4 / GPT-3.5 (cl100k_base) | 4.07 | 4,070,709 | $10.18 |
| SmolLM2 | 5.42 | 5,422,034 | $13.56 |

## Use it on your own text

```bash
python -m pipeline.cli price article.txt --tokenizer o200k --usd-per-mtok 2.50
python -m pipeline.cli matrix article.txt          # six tokenizers, side by side
python -m pipeline.cli matrix article.txt --all    # all fifteen
python -m pipeline.cli compare arabic.txt english.txt
```

`compare` is the one that settles arguments: give it the same content in Arabic and in English, and it prints the multiplier for your text rather than a benchmark average.

```
$ python -m pipeline.cli compare article.ar.txt article.en.txt
same content, Arabic vs English
  tokenizer       arabic   english   ratio
  o200k               32        32    1.00
  cl100k              79        32    2.47
  llama3              46        32    1.44
  qwen25              42        32    1.31
  gemma2              44        33    1.33
  mistral             33        32    1.03
```

## Reproduce it

```bash
git clone https://github.com/AhmedMarzouk-AI/arabic-token-tax.git
cd arabic-token-tax
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make data      # 550 MB, six sources, sha256 recorded in data/raw/manifest.json
make cache     # one pass over the corpora, 11 MB of parquet
make measure   # 15 tokenizers, about two and a half minutes on one core
make merge     # tables and results.json
make readme    # this file, re-rendered from results.json
make test
```

`make measure` runs one tokenizer per process and writes `data/processed/partial/<tokenizer>.json`, so a run that dies at tokenizer twelve does not lose the first eleven. Use `make measure ONLY=o200k,cl100k` to measure a subset.

## What went in

| Source | What it is | Used for | Texts measured |
|---|---|---|---|
| [FLORES-200 devtest](https://huggingface.co/datasets/bri25yu/flores200_devtest_translation_pairs) | Human translations of the same 1,012 sentences into 200+ languages | The same content across nine varieties | 1,012 sentences x 9 varieties |
| [OPUS Tatoeba](https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/moses/ar-en.txt.zip) | Everyday sentence pairs | Arabic against English, short text | 20,000 pairs |
| [OPUS TED2020](https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/ar-en.txt.zip) | Talk transcripts and translations | Arabic against English, spoken register | 5,000 pairs |
| [OPUS Wikipedia](https://object.pouta.csc.fi/OPUS-Wikipedia/v1.0/moses/ar-en.txt.zip) | Encyclopedia articles and translations | Arabic against English, formal prose | 5,000 pairs |
| [arabic-dialect-corpus](https://huggingface.co/datasets/dataflare/arabic-dialect-corpus) | Dialect-labelled utterances | Real dialect text by variety | 17,311 utterances |
| [1.9M Egyptian Corpus](https://huggingface.co/datasets/Prickly-Labs/1.9M-Egyptian-Corpus) | Egyptian Arabic documents | Egyptian text at scale | 20,000 documents |

Every source is public and ungated. `data/raw/manifest.json` records the URL, byte size and sha256 of each file that was actually downloaded.

One independent check on the counting itself: the dialect corpus ships its own `cl100k_base` token count per row. This pipeline reproduces that column exactly on 3,000 rows, with zero mismatches (`tests/test_benchmark.py::test_counts_match_published_column`).

The 15 tokenizers: o200k_base, cl100k_base, Llama 3, Qwen2.5, Gemma 2, Mistral NeMo, SmolLM2, BLOOM, NLLB-200, mT5, AraGPT2, AraBERT v02, MARBERT, CAMeL-BERT mix, bert-base-arabic. The full list with model ids is in `pipeline/config.py`.

## What this does not say

- **It measures tokens, not quality.** A tokenizer that charges fewer tokens for Arabic is not necessarily better at Arabic. This repository says nothing about accuracy, only about what you are billed.
- **FLORES dialect translations are somewhat MSA-flavoured.** They are professional translations, not naturally written dialect. That is why the dialect claim is triangulated with 17,311 utterances of real dialect text, where tokens per word tells the same story: Egyptian 1.84, Gulf 1.78, Iraqi 1.99 against 2.04 for everyday MSA.
- **Thin cells.** The dialect corpus has 319 Maghrebi and 19 Sudanese utterances. Those rows carry their document count in the table; do not read the Sudanese row as a result.
- **The sampling is fixed, not exhaustive.** Documents are sampled with seed 42 at the sizes in `pipeline/config.py`. The ratios were recomputed on three different TED2020 samples and move by at most 1.6%, which is the number to hold in your head when comparing two tokenizers that sit close together.
- **Prices change.** The dollar column uses one example rate so the table is readable. The measurement is the ratio, and the ratio is what stays true.
- **Word counts are a definition, not a fact.** A word here is a whitespace chunk containing at least one letter or digit, because Arabic punctuation is usually glued to the word.
- **Special tokens are excluded.** Every count is `add_special_tokens=False`, so a WordPiece count does not include [CLS] and [SEP]. That is the fair comparison, but a BERT pipeline that adds them pays two more tokens per sequence.

## Files

```
pipeline/config.py      sources, tokenizers, sample sizes, labels
pipeline/fetch.py       download and hash every source
pipeline/corpora.py     every corpus into one shape
pipeline/build_cache.py one pass over the corpora
pipeline/tokenizers.py  token counting, no torch, no truncation
pipeline/measure.py     the measurement, one tokenizer at a time
pipeline/tables.py      this README, rendered from results.json
pipeline/cli.py         ttax: price, matrix, compare
data/processed/         every table as CSV, plus results.json
```

## Licence

Code MIT. The corpora keep their own licences; see each source link.
