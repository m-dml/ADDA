"""Utility functions for batching and unbatching objects.

This module provides functions to split and concatenate objects along a batch dimension. It is used to handle the
batching and unbatching of objects in the system and observation modules.
"""

import copy

from adda.system.state import cat, State


def _require_batch_attrs(obj) -> tuple[str, ...]:
    attrs = getattr(type(obj), "_batch_attrs", None)
    if not attrs:
        raise TypeError(f"split and concat are not supported for {type(obj).__name__}")
    return attrs


def _present_batch_attrs(obj) -> tuple[str, ...]:
    return tuple(name for name in _require_batch_attrs(obj) if getattr(obj, name) is not None)


def _time_invariant(obj) -> frozenset:
    return frozenset(getattr(type(obj), "_time_invariant", ()))


def split(obj, dim: int):
    """Split an object along one batch dimension. Dimension 0 is the ensemble axis and dimension 1 is time. Each piece
    keeps that dimension with length 1. A State is sliced directly. A list or tuple is split elementwise. Any other
    object must define _batch_attrs; each of those attributes is split and placed on a shallow copy.

    NOTE: On dimension 0 every piece keeps the full time axis. On dimension 1 each
    piece keeps the single timestamp at that index.

    Args:
        obj: State, list, tuple, or an object with _batch_attrs.
        dim: 0 for the ensemble axis, 1 for time.
    Returns:
        One object per index along dim.
    Raises:
        TypeError: obj has no _batch_attrs.
    """
    assert dim in [0, 1], f"argument dim must be 0 or 1, got {dim}"
    if isinstance(obj, State):
        n = obj.fields.batch_size[dim]
        if dim == 0:
            return [obj[i : i + 1] for i in range(n)]
        return [obj[:, i : i + 1] for i in range(n)]
    if isinstance(obj, (list, tuple)):
        return [type(obj)(row) for row in zip(*(split(x, dim) for x in obj))]
    names = _present_batch_attrs(obj)
    if dim == 1:
        frozen = _time_invariant(obj)
        names = tuple(name for name in names if name not in frozen)
    parts = {name: split(getattr(obj, name), dim) for name in names}
    out = []
    for i in range(len(next(iter(parts.values())))):
        clone = copy.copy(obj)
        for name, pieces in parts.items():
            setattr(clone, name, pieces[i])
        out.append(clone)
    return out


def concat(objs, dim: int):
    """Concatenate objects along an existing batch dimension. Dimension 0 is the ensemble axis and dimension 1 is time.
    States are joined with State.cat. Lists and tuples are concatenated elementwise. Any other object must define
    _batch_attrs; the result is a shallow copy of the first object with each of those attributes concatenated.

    NOTE: On dimension 0 the batch grows and the result keeps the first object's
    time axis. A State has one time axis for the whole batch, so the other
    axes are dropped and their values are not checked. On dimension 1 the
    time axes are placed end to end, in the same order as the fields.

    Args:
        objs: Objects of the same kind. Must be non-empty.
        dim: 0 for the ensemble axis, 1 for time.
    Returns:
        The concatenated object.
    Raises:
        TypeError: the objects have no _batch_attrs.
    """
    assert dim in [0, 1], f"argument dim must be 0 or 1, got {dim}"
    if isinstance(objs[0], State):
        return cat(objs, dim)
    if isinstance(objs[0], (list, tuple)):
        return type(objs[0])(concat(col, dim) for col in zip(*objs))
    merged = copy.copy(objs[0])
    names = _present_batch_attrs(merged)
    for other in objs[1:]:
        if _present_batch_attrs(other) != names:
            raise ValueError("optional fields differ within the batch")
    if dim == 1:
        frozen = _time_invariant(merged)
        names = tuple(name for name in names if name not in frozen)
    for name in names:
        setattr(merged, name, concat([getattr(o, name) for o in objs], dim))
    return merged


def slice_time(obj, start: int, end: int):
    """Return a copy restricted to the half-open time range [start, end).

    A State is indexed on its time axis. A list or tuple is sliced elementwise. None is returned unchanged. Any other
    object must define _batch_attrs; each of those attributes is sliced and placed on a shallow copy. Attributes listed
    in _time_invariant are left as they are.
    """
    if obj is None:
        return None
    if isinstance(obj, State):
        return obj[:, start:end]
    if isinstance(obj, (list, tuple)):
        return type(obj)(slice_time(item, start, end) for item in obj)
    clone = copy.copy(obj)
    frozen = _time_invariant(obj)
    for name in _present_batch_attrs(obj):
        if name not in frozen:
            setattr(clone, name, slice_time(getattr(obj, name), start, end))
    return clone


def time_length(obj) -> int:
    """Return the length of the time axis."""
    if isinstance(obj, State):
        return int(obj.fields.batch_size[1])
    if isinstance(obj, (list, tuple)):
        return time_length(obj[0])
    frozen = _time_invariant(obj)
    for name in _present_batch_attrs(obj):
        if name not in frozen:
            return time_length(getattr(obj, name))
    raise TypeError(f"no time axis on {type(obj).__name__}")
