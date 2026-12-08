"""The pickle of a multi-worker map callable: a captured tokenizer goes through the C pickler and a worker still
rebuilds the callable a pool task would carry."""

import pickle
import sys
import types

import pytest
from multiprocess.reduction import ForkingPickler
from tokenizers import Tokenizer, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import coordinated_map
from halo.data.pipeline.coordinated_map import _PickledOnceCallable

_TEXT = "a b c b a"


def _tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel({"a": 0, "b": 1, "c": 2, "[UNK]": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


def _row_function(tokenizer):
    def encode(text):
        return tokenizer(text)["input_ids"]

    def process_row(row):
        return {"input_ids": encode(row["text"]), "unk": tokenizer.unk_token_id}

    return process_row


def _payload(fn) -> bytes:
    """The bytes a pool task carries for ``fn``."""
    return _PickledOnceCallable(fn, None, "key").__reduce__()[1][0]


def _closure(fn) -> dict:
    return dict(zip(fn.__code__.co_freevars, (cell.cell_contents for cell in fn.__closure__), strict=True))


def test_worker_copy_matches_the_pool_pickle():
    process_row = _row_function(_tokenizer())
    row = {"text": _TEXT}
    by_pool = ForkingPickler.loads(bytes(ForkingPickler.dumps(process_row)))
    by_map = pickle.loads(pickle.dumps(_PickledOnceCallable(process_row, None, "key")))
    assert by_map(row) == by_pool(row) == process_row(row) == {"input_ids": [0, 1, 2, 1, 0], "unk": 3}
    # One tokenizer in the worker, as the pool's pickle rebuilds it, not one for each function that holds it.
    assert _closure(_closure(by_map)["encode"])["tokenizer"] is _closure(by_map)["tokenizer"]


def test_tokenizer_goes_through_the_c_pickler(monkeypatch):
    calls = []
    c_pickle = coordinated_map._c_pickle

    def counting_pickle(obj):
        calls.append(type(obj))
        return c_pickle(obj)

    monkeypatch.setattr(coordinated_map, "_c_pickle", counting_pickle)
    wrapped = _PickledOnceCallable(_row_function(_tokenizer()), None, "key")
    first = wrapped.__reduce__()
    assert calls == [PreTrainedTokenizerFast]
    assert wrapped.__reduce__()[1][0] is first[1][0]
    assert calls == [PreTrainedTokenizerFast]


def test_fn_kwargs_tokenizer_goes_through_the_c_pickler():
    def tokenize(row, tokenizer):
        return tokenizer(row["text"])["input_ids"]

    wrapped = _PickledOnceCallable(tokenize, {"tokenizer": _tokenizer()}, "key")
    assert pickle.loads(pickle.dumps(wrapped))({"text": _TEXT}) == [0, 1, 2, 1, 0]


def test_tokenizer_the_c_pickler_refuses_stays_with_the_pool_pickler():
    tokenizer = _tokenizer()
    tokenizer.held_by_value = lambda text: text.upper()
    process_row = _row_function(tokenizer)
    copy = ForkingPickler.loads(_payload(process_row))
    assert copy({"text": _TEXT}) == process_row({"text": _TEXT})
    assert _closure(copy)["tokenizer"].held_by_value("a") == "A"


_MAIN_SOURCE = """
class MainTokenizer(PreTrainedTokenizerFast):
    pass


def main_helper(text):
    return text.upper()
"""


@pytest.mark.parametrize("held", ["class", "function"])
def test_a_name_of_main_reaches_a_worker_with_another_main(monkeypatch, held):
    """A tokenizer class or a function a script defines: the C pickler would write the name alone, which loads only
    where ``__main__`` is that script."""
    script = types.ModuleType("__main__")
    script.PreTrainedTokenizerFast = PreTrainedTokenizerFast
    exec(_MAIN_SOURCE, script.__dict__)
    monkeypatch.setitem(sys.modules, "__main__", script)
    tokenizer = _tokenizer()
    if held == "class":
        tokenizer = script.MainTokenizer(tokenizer_object=tokenizer.backend_tokenizer, unk_token="[UNK]")
    else:
        tokenizer.helper = script.main_helper
    assert pickle.loads(pickle.dumps(tokenizer))("a b")["input_ids"] == [0, 1]
    process_row = _row_function(tokenizer)
    payload = _payload(process_row)
    monkeypatch.setitem(sys.modules, "__main__", types.ModuleType("__main__"))
    copy = ForkingPickler.loads(payload)
    assert copy({"text": _TEXT}) == process_row({"text": _TEXT})
    if held == "class":
        assert type(_closure(copy)["tokenizer"]).__name__ == "MainTokenizer"
    else:
        assert _closure(copy)["tokenizer"].helper("a") == "A"


def test_callable_without_a_tokenizer_keeps_the_pool_bytes():
    def add(row, offset=3):
        return {"value": row["value"] + offset}

    assert _payload(add) == bytes(ForkingPickler.dumps(add))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
