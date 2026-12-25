KEYS := o200k cl100k llama3 qwen25 gemma2 mistral smollm2 bloom nllb mt5 aragpt2 arabert marbert camelbert asafaya
ONLY ?= $(KEYS)

.PHONY: all data cache measure merge readme test clean

all: data cache measure merge readme

data:
	python -m pipeline.fetch

cache:
	python -m pipeline.build_cache

# One process per tokenizer: a 256k-vocabulary tokenizer plus a batch of
# documents is most of a small machine's memory, and a crash loses one
# tokenizer rather than the run.
measure:
	mkdir -p data/processed/partial
	for key in $(ONLY); do python -m pipeline.measure --only $$key || exit 1; done

merge:
	python -m pipeline.measure --merge

readme:
	python -m pipeline.tables

test:
	python -m pytest -q tests

clean:
	rm -rf data/processed/partial data/processed/cache
