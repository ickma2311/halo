#!/usr/bin/env python3
"""The chunk cache before the offset-free encoder: the ids of the HF call on every text, cold and warm, as arrays that
a dataset writer types as it types lists, and no cache for a tokenizer whose split is not the known one."""

import itertools
import random
import re
from collections.abc import Callable

import numpy as np
import pytest
from datasets import Dataset
from multiprocess.reduction import ForkingPickler
from tokenizers import AddedToken, Regex, Tokenizer, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import text_rows
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.model_loading import tokenizer_backend as tb
from halo.model_loading.tokenizer_backend import build_chunk_cached_encoder
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

# Characters of every class the split pattern names, and the ones a cut could wrongly part.
_ALPHABET = (
    *" \n\r\t\x0b\x0c\x1c\x00\x85\xa0  　",
    *"  \n" * 4,
    *"abcXYZ019.,;:!?'\"()-_/\\<>|@#$%&*+=~`[]{}" * 2,
    *"éñ中かкΏ​﻿’“—…🙂ſK",
    *("'s", "'ll", " '", "'RE", "\r\n", "<e", "os>", "<eos>"),
)
_TEXTS = (
    *tb._CUT_PROBE_TEXTS,
    "The quick brown fox, the lazy dog; the fox's 12 dogs.\n\nThe end.",
    "before <eos> after",
    " ",
    "\n",
)


def _random_texts(count: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choices(_ALPHABET, k=rng.randint(1, 40))) for _ in range(count)]


def _bpe_tokenizer(
    *, split: str = tb._ONE_DIGIT_SPLIT, normalizer=None, add_prefix_space: bool = False, dropout: float | None = None
) -> PreTrainedTokenizerFast:
    """A byte-level BPE tokenizer trained on every pair of :data:`_ALPHABET`, so that a merge exists inside the
    pieces of the split and a cut that parts a piece changes the ids."""
    backend = Tokenizer(BPE())
    backend.normalizer = normalizers.NFC() if normalizer is None else normalizer
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(split), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=add_prefix_space, use_regex=False),
        ]
    )
    trainer = BpeTrainer(
        vocab_size=6000,
        special_tokens=["<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    pairs = [first + second for first, second in itertools.product(dict.fromkeys(_ALPHABET), repeat=2)]
    backend.train_from_iterator([*pairs, *_TEXTS, *_random_texts(500, seed=1)], trainer)
    if dropout is not None:
        backend.model.dropout = dropout
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerFast:
    return _bpe_tokenizer()


def _hf_ids(tokenizer: PreTrainedTokenizerFast, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]


def _backend_ids(tokenizer: PreTrainedTokenizerFast, texts: list[str]) -> list[list[int]]:
    return [encoding.ids for encoding in tokenizer.backend_tokenizer.encode_batch(texts, add_special_tokens=False)]


def _as_list(ids: np.ndarray) -> list[int]:
    assert isinstance(ids, np.ndarray) and ids.dtype == np.int64 and ids.ndim == 1
    return ids.tolist()


def _cached_ids(tokenizer: PreTrainedTokenizerFast) -> Callable[[str], list[int]]:
    """The chunk-cached encoder of ``tokenizer``, its int64 array as a list for a comparison with the HF call."""
    encode = build_chunk_cached_encoder(tokenizer)
    assert encode is not None
    return lambda text: _as_list(encode(text))


def test_chunk_cached_ids_match_the_hf_call_cold_and_warm(tokenizer):
    encode = _cached_ids(tokenizer)
    texts = [*_TEXTS, *_random_texts(3000)]
    expected = [_hf_ids(tokenizer, text) for text in texts]
    assert [encode(text) for text in texts] == expected
    assert [encode(text) for text in texts] == expected


def test_the_test_tokenizer_merges_inside_pieces(tokenizer):
    """Without such merges the comparisons above would pass for any cut."""
    backend = tokenizer.backend_tokenizer
    for piece in (" a", ".\n", "\n\n", "'s", " .", "\t\t"):
        assert len(backend.encode(piece, add_special_tokens=False).ids) == 1, piece


def test_every_cut_holds_next_to_every_bmp_character(tokenizer):
    """Each cut rule with every character on the side that the rule leaves open: a character the expressions take
    for the wrong class would part a piece of the split."""
    encode = _cached_ids(tokenizer)
    characters = [chr(code) for code in range(0x10000) if not 0xD800 <= code <= 0xDFFF]
    for template in ("a{} b", "  {}  b", "a.\n{}b", "a \r\n{}'s", "7{}b", "x{}b", " {}7", "a{}\n\nb", "'{} 's"):
        texts = [template.format(character) for character in characters]
        differing = [
            text for text, ids in zip(texts, _backend_ids(tokenizer, texts), strict=True) if encode(text) != ids
        ]
        assert not differing, (template, differing[:5])


def test_a_text_with_an_added_token_takes_the_whole_text_encoder(tokenizer, monkeypatch):
    encode = _cached_ids(tokenizer)
    whole_texts = []
    plain = tb.offset_free_input_ids
    monkeypatch.setattr(tb, "offset_free_input_ids", lambda tok, text: whole_texts.append(text) or plain(tok, text))
    for text in ("no token here <eo s>", "a <eos> b", "<eos>", "a<eos>'s b"):
        assert encode(text) == _hf_ids(tokenizer, text)
    assert whole_texts == ["a <eos> b", "<eos>", "a<eos>'s b"]


@pytest.mark.parametrize(
    "changes",
    [
        {"split": tb._ONE_DIGIT_SPLIT.replace(r"\p{N}|", r"\p{N}{1,3}|")},
        {"normalizer": normalizers.NFKC()},
        {"normalizer": normalizers.Sequence([normalizers.NFC(), normalizers.Lowercase()])},
        {"add_prefix_space": True},
        {"dropout": 0.5},
    ],
    ids=["another split", "NFKC", "lowercase", "prefix space", "dropout"],
)
def test_the_cache_is_refused_for_an_unknown_split(changes):
    assert build_chunk_cached_encoder(_bpe_tokenizer(**changes)) is None


class _PythonStep:
    """A normalizer and a pre-tokenizer written in Python: the Rust tokenizer cannot give the state of either."""

    def normalize(self, normalized):
        normalized.lowercase()

    def pre_tokenize(self, pretokenized):
        pretokenized.split(lambda index, piece: piece.split(" ", "removed"))


@pytest.mark.parametrize("part", ["normalizer", "pre_tokenizer", "pre_tokenizer in a sequence"])
def test_the_cache_is_refused_for_a_step_written_in_python(part):
    backend = Tokenizer(BPE({"a": 0, "b": 1, "c": 2, "[UNK]": 3}, [], unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="c")
    if part == "normalizer":
        tokenizer.backend_tokenizer.normalizer = normalizers.Normalizer.custom(_PythonStep())
    else:
        step = pre_tokenizers.PreTokenizer.custom(_PythonStep())
        in_sequence = pre_tokenizers.Sequence([step, pre_tokenizers.Whitespace()])
        tokenizer.backend_tokenizer.pre_tokenizer = step if part == "pre_tokenizer" else in_sequence
    assert build_chunk_cached_encoder(tokenizer) is None
    row = build_text_row_processor(tokenizer, max_length=8)({"text": "a b c b"})
    assert list(row["input_ids"])[:4] == _hf_ids(tokenizer, "a b c b") == [0, 1, 2, 1]


def test_the_cache_is_refused_for_an_added_token_the_normalizer_can_form():
    tokenizer = _bpe_tokenizer()
    tokenizer.backend_tokenizer.add_tokens([AddedToken("é!", normalized=True)])
    assert build_chunk_cached_encoder(tokenizer) is None


def test_the_cache_is_refused_where_the_offset_free_encoder_is(monkeypatch, tokenizer):
    monkeypatch.setattr(tb, "supports_offset_free_encoding", lambda tokenizer: False)
    assert build_chunk_cached_encoder(tokenizer) is None


def test_the_cache_is_refused_when_a_probe_diverges(monkeypatch, tokenizer):
    """A cut inside a word: the start-up comparison with the HF call catches it."""
    monkeypatch.setattr(tb, "_CHUNKS", re.compile(r".", re.DOTALL))
    assert build_chunk_cached_encoder(tokenizer) is None


def test_a_full_cache_is_emptied_and_the_ids_stay(monkeypatch, tokenizer):
    monkeypatch.setattr(tb, "_MAX_CACHED_CHUNKS", 50)
    encode = _cached_ids(tokenizer)
    texts = _random_texts(400, seed=2)
    assert [encode(text) for text in texts] == [_hf_ids(tokenizer, text) for text in texts]


def test_text_without_repeats_steps_around_the_cache_and_comes_back(monkeypatch, tokenizer):
    monkeypatch.setattr(tb, "_CACHE_WINDOW_CHARS", 2000)
    monkeypatch.setattr(tb, "_FIRST_BYPASS_CHARS", 3000)
    encode = _cached_ids(tokenizer)
    whole_texts = []
    plain = tb.offset_free_input_ids
    monkeypatch.setattr(tb, "offset_free_input_ids", lambda tok, text: whole_texts.append(text) or plain(tok, text))
    rng = random.Random(3)
    new_words = [" ".join("".join(rng.choices("abcdefghij", k=8)) for _ in range(40)) for _ in range(30)]
    assert [encode(text) for text in new_words] == [_hf_ids(tokenizer, text) for text in new_words]
    # A window of 2,000 characters through the cache, then 3,000 characters around it, then the cache again.
    assert whole_texts
    assert whole_texts[0] not in new_words[:5]
    assert set(new_words) - set(whole_texts)
    whole_texts.clear()
    repeated = ["the same words again and again " * 12] * 400
    assert [encode(text) for text in repeated] == [_hf_ids(tokenizer, text) for text in repeated]
    assert len(whole_texts) < 100


def test_a_pickled_encoder_gives_the_same_ids(tokenizer):
    encode = build_chunk_cached_encoder(tokenizer)
    copy = ForkingPickler.loads(ForkingPickler.dumps(encode))
    for text in (*_TEXTS, ""):
        assert _as_list(copy(text)) == _as_list(encode(text)) == _hf_ids(tokenizer, text)


def _row_processors(monkeypatch, tokenizer, **knobs):
    """The text row processor of ``tokenizer`` behind the chunk cache, and the one without the cache."""
    cached = build_text_row_processor(tokenizer, **knobs)
    monkeypatch.setattr(text_rows, "build_chunk_cached_encoder", lambda tokenizer: None)
    return cached, build_text_row_processor(tokenizer, **knobs)


@pytest.mark.parametrize("truncate", [True, False])
@pytest.mark.parametrize("append_eos", [True, False])
def test_text_rows_are_the_same_with_and_without_the_cache(monkeypatch, tokenizer, truncate, append_eos):
    rows = [{"text": text} for text in (*_TEXTS, "", "the fox " * 9, *_random_texts(200, seed=4))]
    cached, plain = _row_processors(monkeypatch, tokenizer, max_length=12, truncate=truncate, append_eos=append_eos)
    for row in rows:
        assert {column: _as_list(ids) for column, ids in cached(row).items()} == plain(row), row


@pytest.mark.parametrize("texts", [("", "", "", "a b", "the fox " * 9, ""), ("a b", "", "7 dogs.\n", "")])
def test_a_dataset_map_writes_the_same_table_with_and_without_the_cache(monkeypatch, tokenizer, texts):
    """Array rows through the writer ``datasets`` gives a map: the column types and the values of list rows, also
    where the first writer batch holds only rejection rows."""
    cached, plain = _row_processors(monkeypatch, tokenizer, max_length=12)
    source = Dataset.from_dict({"text": [*texts, *_random_texts(50, seed=6)]})
    tables = [
        source.map(rows, remove_columns=["text"], writer_batch_size=3, load_from_cache_file=False).data.table
        for rows in (cached, plain)
    ]
    assert tables[0].schema.equals(tables[1].schema)
    assert tables[0].combine_chunks().equals(tables[1].combine_chunks())


def test_qwen3_takes_the_cache_and_keeps_its_ids():
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    encode = _cached_ids(tokenizer)
    texts = [*_TEXTS, "<|im_start|>user\nhi<|im_end|>\n", *_random_texts(2000, seed=5)]
    for _ in range(2):
        assert [encode(text) for text in texts] == [_hf_ids(tokenizer, text) for text in texts]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
