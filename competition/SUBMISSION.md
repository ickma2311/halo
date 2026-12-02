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

Halo's raw-text data bake tokenizes each document, drops the rejected rows and packs the rest. Two steps did work that the
result never uses. The filter after the tokenizing map built every row's token lists in Python only to test that `input_ids`
is not empty and that the attention mask is not all zero; `coordinated_filter_rejected` now makes that test a batch at a time on
the Arrow list offsets and values, and keeps the row predicate for every column type that is not an integer list. The row
processor asked the HF tokenizer for ids and got character offsets for every token as well; `build_text_row_processor` now uses
the Rust tokenizer's offset-free batch encoder when `supports_offset_free_encoding` finds identical ids on the probe set that
Halo already uses for its gigatoken backend. Any other tokenizer, and a gigatoken proxy, keeps the HF call. The baked rows are
the same: the kit's `batch_digests` check passed on every repeat.

## Result

2,822.6 to 4,107.1 input rows per second on the reference row `qwen3-4b-data-processing-cpu16`, a gain of 1.455, at
3 repeats per side with one discarded warm-up launch per side. Conditions: CPU only, 16 map workers on 16 pinned
CPUs of a node with one H100, a cold run of the whole 100,000-row FineWeb-Edu sample per launch, max_length 4,096, no seed (the
row has none). One measured point:

- whole sample: 2,822.6 to 4,107.1

Measured with the reference kit on Modal, on the CPUs of a node with one H100; the kit pinned 16 CPUs. An earlier run of the same two commits on a CPU-only Modal node gave a gain of 1.374 on this row. In the reported run the base side's load stage was about 1.4 s slower than the head side's, and this change does not touch the load, so part of the reported gain is run-to-run variation. The same commits passed the inputs and batch_digests checks on the two CPU rows of each of the five other tokenizers, with gains from 1.24 to 1.49 on CPU-only Modal nodes. The tokenization category of this change is on the branch opt-hf-tokenization.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

It needs no GPU work; it was measured on a node with one H100 and takes about 3 minutes from an empty scratch root, the
tokenizer download and the sample fetch included.

## What it builds on

The offset-free batch encoder of the Hugging Face `tokenizers` library (`Tokenizer.encode_batch_fast`), which Halo already
depends on, and Halo's own probe set for tokenizer backends.

## Limits

The offset-free encoder is used only for raw-text rows (mode: text) and only for Rust-backed tokenizer classes that transformers defines; chat rows, a gigatoken proxy and any tokenizer whose ids differ on the probe set keep the HF call. The Arrow filter applies when input_ids and attention_mask are integer lists; other column types keep the row predicate. Not measured: GPU training rows, chat-mode preparation, and hosts other than Modal. The change does not touch the active training loop.

## Acknowledgment

- Rules read and accepted by: @ickma2311, 2026-12-01
