# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @ickma2311
- Branch of the public fork that holds the final code: opt-hf-data-processing

## What changed and why

Halo's raw-text data bake tokenizes each document, drops the rejected rows and packs the rest. Most of its time is in the
tokenizing map. Five changes remove work there that the baked rows do not need.

- Chunk cache. A corpus repeats its words. `build_chunk_cached_encoder` cuts a text only where the tokenizer's split pattern
  cannot be changed by the cut, keeps the ids of each chunk, and sends only new pieces to the Rust encoder. It is used only for
  a tokenizer whose normalizer, split and added tokens are the ones the cut rules are written for, and only when two passes
  over a probe set give the ids of the HF call.
- Array rows. Behind the cache, a row reaches the dataset writer as integer arrays, which the writer reads without a Python
  integer for each token.
- Offset-free encoding. Without the cache, the row processor uses the Rust tokenizer's offset-free batch encoder when
  `supports_offset_free_encoding` finds identical ids on Halo's probe set.
- Pickle. The map callable's tokenizer goes to the workers through the C pickler, not through the pool's Python pickler.
- Rejected rows. `coordinated_filter_rejected` judges a batch on the Arrow list offsets and values, and keeps the row predicate
  for every column type that is not an integer list.

The baked rows are the same: the kit's `batch_digests` check passed on every repeat.

## Result

3,089.7 to 7,627.8 input rows per second on the reference row `qwen3-4b-data-processing-cpu16`, a gain of 2.469, at
3 repeats per side with one discarded warm-up launch per side. Conditions: CPU only, 16 map workers on 16 pinned
CPUs of a node with one H100, a cold run of the whole 100,000-row FineWeb-Edu sample per launch, max_length 4,096, no seed (the
row has none). One measured point:

- whole sample: 3,089.7 to 7,627.8

Measured with the reference kit on Modal. Other kit runs on this row gave 2.189 (a node with one H100, where the untouched load stage took 5.0 s and 5.9 s on average against 2.3 s here), 2.742 and 2.400 (CPU-only nodes), all for commits before the last code commit, which adds two refusals that this row does not trigger. Only Qwen3's tokenizer takes the chunk cache. The five other pinned tokenizers passed the kit's checks on their two CPU rows with gains from 1.37 to 1.81. The first version of this submission gave 1.286 and 1.318 on the two Qwen3 rows. The tokenization category is on the branch opt-hf-tokenization.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

It needs no GPU work; it was measured on a node with one H100 and takes about 2 minutes (97 s and 126 s measured in two jobs) from an empty scratch root, the
tokenizer download and the sample fetch included.

## What it builds on

The offset-free batch encoder of the Hugging Face `tokenizers` library (`Tokenizer.encode_batch_fast`), which Halo already
depends on, and Halo's own probe set for tokenizer backends.

## Limits

The chunk cache is used only for raw-text rows (mode: text) and only for a tokenizer with the Rust pipeline of the Qwen tokenizers (no normalizer or NFC, their split pattern, byte-level BPE without a prefix space or dropout); of the six pinned tokenizers only Qwen3's takes it. Each map worker's cache holds at most 524,288 chunks (about 140 MB). Text with few repeated words gains nothing from the cache. The offset-free encoder is refused for slow tokenizers, for tokenizer classes that transformers does not define, and when a probe gives different ids; chat rows and a gigatoken proxy keep their encoders. The Arrow filter applies to integer-list columns; one difference: a row with empty input_ids and a non-zero mask is dropped under every dataset format. Not measured: GPU training rows, chat-mode and VLM preparation, the run-time callers of the filter, launches with more than one rank, and hosts other than Modal. The change does not touch the active training loop. The full list is in `competition/submission.yaml`.

## Acknowledgment

- Rules read and accepted by: @ickma2311, 2026-12-01
