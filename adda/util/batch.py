""" Utility functions for batching and unbatching objects.

This module provides functions to split and concatenate objects along a batch dimension.
It is used to handle the batching and unbatching of objects in the system and observation modules.
"""
import copy

from adda.system.state import State

def _require_batch_attrs(obj) -> tuple[str, ...]:
    attrs = getattr(type(obj), "_batch_attrs", None)
    if not attrs:
        raise TypeError(f"split and concat are not supported for {type(obj).__name__}")
    return attrs


def split(obj, dim: int):
    """Split an object along one batch dimension.
    Dimension 0 is the ensemble axis and dimension 1 is time. Each piece keeps
    that dimension with length 1. A State is sliced directly. A list or tuple is
    split elementwise. Any other object must define _batch_attrs; each of those
    attributes is split and placed on a shallow copy.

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
    if isinstance(obj, State):
        n = obj.fields.batch_size[dim]
        if dim == 0:
            return [obj[i : i + 1] for i in range(n)]
        return [obj[:, i : i + 1] for i in range(n)]
    if isinstance(obj, (list, tuple)):
        return [type(obj)(row) for row in zip(*(split(x, dim) for x in obj))]
    parts = {name: split(getattr(obj, name), dim) for name in _require_batch_attrs(obj)}
    out = []
    for i in range(len(next(iter(parts.values())))):
        clone = copy.copy(obj)
        for name, pieces in parts.items():
            setattr(clone, name, pieces[i])
        out.append(clone)
    return out

def concat(objs, dim: int):
    """Concatenate objects along an existing batch dimension.
    Dimension 0 is the ensemble axis and dimension 1 is time. States are joined
    with State.cat. Lists and tuples are concatenated elementwise. Any other
    object must define _batch_attrs; the result is a shallow copy of the first
    object with each of those attributes concatenated.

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
    if isinstance(objs[0], State):
        out = objs[0]
        for other in objs[1:]:
            out = out.cat(other, dim)
        return out
    if isinstance(objs[0], (list, tuple)):
        return type(objs[0])(concat(col, dim) for col in zip(*objs))
    merged = copy.copy(objs[0])
    for name in _require_batch_attrs(merged):
        setattr(merged, name, concat([getattr(o, name) for o in objs], dim))
    return merged
