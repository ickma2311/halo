"""The rows a row map emits for a dropped row, the predicate dropping them, per row or per Arrow batch, and the
report of what a filter dropped."""

import logging
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.runtime.ranks import is_local_main_process

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`is_valid_example` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape; a non-text part stays content-bearing, so is refused."""
    if not isinstance(content, list):
        return ""
    if any(part.get("type") != "text" for part in content):
        raise ValueError(f"Only text content can be blanked, got parts of type {[p.get('type') for p in content]}.")
    return [{**part, "text": ""} for part in content]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def is_valid_example(row: dict[str, Any], filter_field: str = "input_ids") -> bool:
    """A content-bearing ``filter_field`` and an ``attention_mask``, where present, that is not all zero."""
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


def _is_integer_list(data_type: pa.DataType) -> bool:
    return (pa.types.is_list(data_type) or pa.types.is_large_list(data_type)) and pa.types.is_integer(
        data_type.value_type
    )


def supports_arrow_validity(schema: pa.Schema, filter_field: str = "input_ids") -> bool:
    """Whether :func:`valid_example_mask` can judge rows of ``schema``: ``filter_field`` and an ``attention_mask``,
    where present, are lists of integers, as every tokenizing map writes them."""
    if filter_field not in schema.names or not _is_integer_list(schema.field(filter_field).type):
        return False
    return "attention_mask" not in schema.names or _is_integer_list(schema.field("attention_mask").type)


def _has_values(lists: pa.Array) -> np.ndarray:
    """Per row of a list array: not null and not empty."""
    offsets = lists.offsets.to_numpy()
    return (offsets[1:] > offsets[:-1]) & ~lists.is_null().to_numpy(zero_copy_only=False)


def _has_nonzero_or_is_null(lists: pa.Array) -> np.ndarray:
    """Per row of an integer list array: null, or holding a non-zero value. A null value counts as zero. Values
    without a null, which is what a tokenizing map writes, are OR-ed row by row in their own buffer: one pass at the
    values' width, where a running count would write eight bytes for each value."""
    offsets = lists.offsets.to_numpy()
    values = lists.values.slice(offsets[0], offsets[-1] - offsets[0])
    starts = offsets - offsets[0]
    is_null = lists.is_null().to_numpy(zero_copy_only=False)
    if values.null_count:
        nonzero = pc.fill_null(pc.not_equal(values, 0), False).to_numpy(zero_copy_only=False)
        seen = np.concatenate(([0], np.cumsum(nonzero, dtype=np.int64)))
        return (seen[starts[1:]] > seen[starts[:-1]]) | is_null
    # Only rows that hold values start a segment: an empty row would take its neighbour's first value.
    held = np.flatnonzero(starts[1:] > starts[:-1])
    has_nonzero = np.zeros(len(lists), dtype=bool)
    if len(held):
        has_nonzero[held] = np.bitwise_or.reduceat(values.to_numpy(), starts[held]) != 0
    return has_nonzero | is_null


def valid_example_mask(batch: pa.Table, filter_field: str = "input_ids") -> list[bool]:
    """:func:`is_valid_example` for every row of an Arrow batch whose schema :func:`supports_arrow_validity`, read
    from the list offsets and values with no Python row built."""
    valid = np.concatenate([_has_values(chunk) for chunk in batch.column(filter_field).chunks] or [np.zeros(0, bool)])
    if "attention_mask" in batch.column_names:
        masks = batch.column("attention_mask").chunks
        valid &= np.concatenate([_has_nonzero_or_is_null(chunk) for chunk in masks] or [np.zeros(0, bool)])
    return valid.tolist()


def dataset_total_size(dataset: Dataset | DatasetDict) -> int:
    if isinstance(dataset, Dataset):
        return len(dataset)
    return sum(len(ds) for ds in dataset.values())


def report_rejected_rows(original_size: int, kept_size: int, context: str) -> None:
    """A WARNING past :data:`_HIGH_REJECTION_WARN_FRACTION`, as a vanishing corpus is a config bug; INFO below."""
    if not is_local_main_process():
        return
    rejected = original_size - kept_size
    fraction = rejected / original_size if original_size > 0 else 0.0
    message = f"Filtered out {rejected}/{original_size} examples ({100 * fraction:.1f}%) rejected during {context}"
    if fraction >= _HIGH_REJECTION_WARN_FRACTION:
        logger.warning(
            f"{message}. A rejection rate this high usually means a config bug — an "
            f"assistant_message_template that never matches the rendered turns, a wrong "
            f"conversation/text field, or a max_length below the typical sequence length."
        )
    else:
        logger.info(message)
