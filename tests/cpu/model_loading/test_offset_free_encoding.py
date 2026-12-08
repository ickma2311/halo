#!/usr/bin/env python3
"""The offset-free encoder of raw text: the ids of the HF call, and the HF call wherever that is not shown."""

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import text_rows
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.model_loading import tokenizer_backend as tb
from halo.model_loading.tokenizer_backend import offset_free_input_ids, supports_offset_free_encoding

_WORDS = ("[UNK]", "<eos>", "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", ".", "text", "between")
_TEXTS = ("the quick brown fox", "the lazy dog . <eos> the fox", "unknown words jumps over", " . ")


class _LocalTokenizer(PreTrainedTokenizerFast):
    """A tokenizer class transformers does not define, as a remote-code tokenizer is."""


def _word_tokenizer(cls: type = PreTrainedTokenizerFast) -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel({word: index for index, word in enumerate(_WORDS)}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return cls(tokenizer_object=backend, unk_token="[UNK]", eos_token="<eos>")


def _hf_ids(tokenizer: PreTrainedTokenizerFast, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]


def test_offset_free_ids_match_the_hf_call():
    tokenizer = _word_tokenizer()
    assert supports_offset_free_encoding(tokenizer)
    for text in _TEXTS:
        assert offset_free_input_ids(tokenizer, text) == _hf_ids(tokenizer, text)


def test_offset_free_ids_drop_a_truncation_and_padding_an_earlier_call_left():
    """The HF call resets both before it encodes; a call that skips it must too."""
    tokenizer = _word_tokenizer()
    tokenizer.pad_token = "[UNK]"
    tokenizer(_TEXTS[0], truncation=True, max_length=2, padding="max_length")
    assert tokenizer.backend_tokenizer.truncation is not None
    assert offset_free_input_ids(tokenizer, _TEXTS[1]) == _hf_ids(tokenizer, _TEXTS[1])


def test_offset_free_encoding_is_refused_outside_transformers_classes():
    assert not supports_offset_free_encoding(_word_tokenizer(_LocalTokenizer))
    assert not supports_offset_free_encoding(object())


def test_offset_free_encoding_is_refused_when_a_probe_diverges(monkeypatch):
    monkeypatch.setattr(tb, "offset_free_input_ids", lambda tokenizer, text: [0])
    assert not supports_offset_free_encoding(_word_tokenizer())


@pytest.mark.parametrize("truncate", [True, False])
def test_text_rows_are_the_same_on_either_encoder(monkeypatch, truncate):
    tokenizer = _word_tokenizer()
    rows = [{"text": text} for text in (*_TEXTS, "", "the " * 9)]
    fast = build_text_row_processor(tokenizer, max_length=6, truncate=truncate)
    monkeypatch.setattr(text_rows, "supports_offset_free_encoding", lambda tokenizer: False)
    plain = build_text_row_processor(tokenizer, max_length=6, truncate=truncate)
    assert [fast(row) for row in rows] == [plain(row) for row in rows]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
