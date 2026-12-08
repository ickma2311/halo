"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids. Raw text
under ``hf`` takes the Rust tokenizer's offset-free encoder where the same probe set shows identical ids, and reaches
it through a cache of text chunks where the tokenizer's split pattern is one whose safe cuts are known."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
from tokenizers import models

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def _offset_free_encodings(tokenizer: PreTrainedTokenizer, texts: list[str]) -> list[Any]:
    """``texts`` through the Rust tokenizer's batch encoder that tracks no character offsets, after the setup the HF
    call makes before it encodes."""
    backend = tokenizer.backend_tokenizer
    if backend.truncation is not None:
        backend.no_truncation()
    if backend.padding is not None:
        backend.no_padding()
    if backend.encode_special_tokens != tokenizer.split_special_tokens:
        backend.encode_special_tokens = tokenizer.split_special_tokens
    return backend.encode_batch_fast(texts, add_special_tokens=False)


def offset_free_input_ids(tokenizer: PreTrainedTokenizer, text: str) -> list[int]:
    """``tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]`` from the offset-free encoder."""
    return _offset_free_encodings(tokenizer, [text])[0].ids


def supports_offset_free_encoding(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether :func:`offset_free_input_ids` may stand in for the HF call: a Rust-backed tokenizer of a class that
    transformers defines, whose ids match the HF call's on the probe set. A gigatoken proxy keeps its own encoder."""
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy or not type(tokenizer).__module__.startswith("transformers."):
        return False
    if not hasattr(getattr(tokenizer, "backend_tokenizer", None), "encode_batch_fast"):
        return False
    return all(
        offset_free_input_ids(tokenizer, text)
        == tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        for text in _equivalence_probes(tokenizer)
    )


# The split of Qwen's byte-level BPE tokenizers: the cl100k pattern with one digit per piece. The Rust tokenizer cuts
# normalized text into this pattern's matches and encodes each piece on its own.
_ONE_DIGIT_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Cuts of raw text under _ONE_DIGIT_SPLIT. A cut is safe where no match of the pattern can hold the character on each
# side of it and no match left of it reads past it, so the text's ids are the ids of the two sides, one after the
# other. The pattern has no look-behind, and its one look-ahead follows a whitespace match. Python's ``\s`` holds
# every character the pattern's ``\s`` holds, so a character these expressions take for non-whitespace is one for the
# pattern too. Chunks cut at two places:
#   - a non-whitespace character, then U+0020: a letter run, a digit and a punctuation run each end before a space,
#     and the line breaks that can trail a punctuation run are not spaces;
#   - CR or LF, then a non-whitespace character: a whitespace run that ends in a line break is taken whole, up to
#     that line break, by the punctuation run before it or by ``\s*[\r\n]+``, and a line break never opens a word.
_CHUNKS = re.compile(r"\s*\S+(?:[^\S ]\s*(?<![\r\n])\S+)*(?:[^\S ]\s*)?|\s+\Z")
# A chunk the cache has not seen is cut further into pieces, at three more places, all between ASCII characters:
#   - a letter, then a digit or a punctuation character: a word and a contraction hold letters only past their start;
#   - a digit, then any character: a digit is a piece of its own;
#   - a punctuation character, then a digit: a punctuation run stops at a digit.
# Leading whitespace stays with the piece it precedes.
_PIECES = re.compile(
    r"\s*(?:[A-Za-z]+(?![A-Za-z])(?=[!-@\[-`{-~]|\Z)|[0-9]|[!-/:-@\[-`{-~]+(?=[0-9])"
    r"|.+?(?:(?<=[A-Za-z])(?=[!-@\[-`{-~])|(?<=[0-9])|(?<=[!-/:-@\[-`{-~])(?=[0-9])|\Z))",
    re.DOTALL,
)
# Texts that put each cut next to what could cross it, for the start-up comparison with the HF call.
_CUT_PROBE_TEXTS = (
    "It's 9:30am, isn't it? we'll pay $1,250.75 (USD) for x2 or 3x... 'quoted' don'ts & can't's",
    "line one.\nline two!\r\n\r\n  indented\tcolumn \n\n\ttab 'n' space  \n trailing   ",
    "naïve café’s “quote” — 12º 3.5×10⁶ x₂ ½ １２３ ＡＢＣ nbsp　wide sep é ǆ's ſ't K'd",
    "a\x0bb\x0cc\x1cd\x85e ​ zero﻿width <not|a|token> <|almost|> </s",
)

# Past either, the cache is emptied: a corpus of ever-new chunks must not grow it without bound.
_MAX_CACHED_CHUNKS = 1 << 19
_MAX_CACHED_CHARS = 1 << 24
# A new piece costs a call into the Rust encoder, several times the encode of its few characters inside a document.
# A window that meets a new piece more often than this encodes whole documents for a while, twice as long each time
# in a row: text with no repeated words would otherwise encode slower through the cache than without it.
_CACHE_WINDOW_CHARS = 1 << 20
_MIN_CHARS_PER_NEW_PIECE = 24
_FIRST_BYPASS_CHARS = 1 << 22
_MAX_BYPASS_CHARS = 1 << 28


def _has_known_split(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether the Rust tokenizer encodes text as :data:`_ONE_DIGIT_SPLIT`'s pieces, each on its own: no normalizer
    but NFC, which composes across none of the cuts, that split, a byte-level step that adds no space and splits
    nothing, and BPE without dropout. An added token the normalizer could bring into being is refused."""
    backend = tokenizer.backend_tokenizer
    if backend.pre_tokenizer is None or not isinstance(backend.model, models.BPE) or backend.model.dropout:
        return False
    try:
        normalizer = None if backend.normalizer is None else json.loads(backend.normalizer.__getstate__())
        split = json.loads(backend.pre_tokenizer.__getstate__())
    except Exception:  # a normalizer or a pre-tokenizer written in Python has no state to read
        return False
    if normalizer not in (None, {"type": "NFC"}):
        return False
    steps = split.get("pretokenizers") if split.get("type") == "Sequence" else None
    if not isinstance(steps, list) or len(steps) != 2:
        return False
    byte_level = {key: value for key, value in steps[1].items() if key != "trim_offsets"}
    return (
        steps[0] == {"type": "Split", "pattern": {"Regex": _ONE_DIGIT_SPLIT}, "behavior": "Isolated", "invert": False}
        and byte_level == {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}
        and (backend.normalizer is None or not any(t.normalized for t in backend.get_added_tokens_decoder().values()))
    )


def _chunk_cached_encoder(tokenizer: PreTrainedTokenizer) -> Callable[[str], np.ndarray]:
    """:func:`offset_free_input_ids`, as an int64 array, for a tokenizer :func:`_has_known_split` accepts, through a
    cache from a chunk of text to its ids: a corpus repeats its words, and the Rust encoder spends most of its time
    finding them. The cache holds each chunk's ids as the array's bytes, so a text's array is one join of its chunks
    and a dataset writer reads it without a Python integer for each id. A text that holds an added token's content
    takes the encoder whole: an added token is matched before the split."""
    added = [token.content for token in tokenizer.backend_tokenizer.get_added_tokens_decoder().values()]
    added = [content for content in added if content]
    added_starts = sorted({content[0] for content in added})
    split_chunks, split_pieces = _CHUNKS.findall, _PIECES.findall
    chunk_ids: dict[str, bytes] = {}
    piece_ids: dict[str, bytes] = {}
    cached_chars = window_chars = window_new_pieces = bypass_chars = 0
    next_bypass_chars = _FIRST_BYPASS_CHARS

    def learn(unseen: set[str]) -> None:
        nonlocal cached_chars, window_new_pieces
        cached_chars += sum(map(len, unseen))
        pieces_by_chunk = [(chunk, split_pieces(chunk)) for chunk in unseen]
        new_pieces = list({piece for _, pieces in pieces_by_chunk for piece in pieces}.difference(piece_ids))
        if new_pieces:
            window_new_pieces += len(new_pieces)
            for piece, encoding in zip(new_pieces, _offset_free_encodings(tokenizer, new_pieces), strict=True):
                piece_ids[piece] = np.array(encoding.ids, dtype=np.int64).tobytes()
        ids_of_piece = piece_ids.__getitem__
        for chunk, pieces in pieces_by_chunk:
            chunk_ids[chunk] = ids_of_piece(pieces[0]) if len(pieces) == 1 else b"".join(map(ids_of_piece, pieces))

    def encode(text: str) -> np.ndarray:
        nonlocal cached_chars, window_chars, window_new_pieces, bypass_chars, next_bypass_chars
        if bypass_chars > 0:
            bypass_chars -= len(text)
            return np.array(offset_free_input_ids(tokenizer, text), dtype=np.int64)
        if any(start in text for start in added_starts) and any(content in text for content in added):
            return np.array(offset_free_input_ids(tokenizer, text), dtype=np.int64)
        chunks = split_chunks(text)
        unseen = set(chunks).difference(chunk_ids)
        if unseen:
            if len(chunk_ids) + len(unseen) > _MAX_CACHED_CHUNKS or cached_chars > _MAX_CACHED_CHARS:
                chunk_ids.clear()
                piece_ids.clear()
                cached_chars = 0
                unseen = set(chunks)
            learn(unseen)
        window_chars += len(text)
        if window_chars >= _CACHE_WINDOW_CHARS:
            if window_new_pieces * _MIN_CHARS_PER_NEW_PIECE > window_chars:
                bypass_chars = next_bypass_chars
                next_bypass_chars = min(next_bypass_chars * 2, _MAX_BYPASS_CHARS)
            else:
                next_bypass_chars = _FIRST_BYPASS_CHARS
            window_chars = window_new_pieces = 0
        return np.frombuffer(b"".join(map(chunk_ids.__getitem__, chunks)), dtype=np.int64)

    return encode


def build_chunk_cached_encoder(tokenizer: PreTrainedTokenizer) -> Callable[[str], np.ndarray] | None:
    """A function of one raw text giving ``tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]``
    as an int64 array through a chunk cache, or ``None`` where that is not shown: the offset-free encoder must stand
    in for the HF call, the split must be the known one, and a first and a second pass over the probe set and the
    cut probes must both give the HF call's ids. The returned function starts with an empty cache, which a map
    worker fills."""
    if not supports_offset_free_encoding(tokenizer) or not _has_known_split(tokenizer):
        return None
    probe_encoder = _chunk_cached_encoder(tokenizer)
    for _ in range(2):
        for text in (*_equivalence_probes(tokenizer), *_CUT_PROBE_TEXTS):
            hf_ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
            if probe_encoder(text).tolist() != hf_ids:
                return None
    return _chunk_cached_encoder(tokenizer)


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor
