"""A small, PyTorch-only implementation of einops' three core operations."""

import math
import re
from numbers import Integral

import torch

__all__ = ["rearrange", "reduce", "repeat"]


def _parse(expression):
    """Each tuple describes one physical dimension; () is a unit dimension."""
    groups, seen = [], set()
    group = None  # group indicates the current parenthesized group being parsed
    tokens = re.findall(r"\.\.\.|[A-Za-z][A-Za-z0-9_]*|[0-9]+|\S", expression)
    for token in tokens:
        if token == "(":
            if group is not None:
                raise ValueError("Nested parentheses are not supported")
            group = []
        elif token == ")":
            if group is None:
                raise ValueError("Unmatched closing parenthesis")
            groups.append(tuple(group))
            group = None
        else:
            if token != "1":
                if token != "..." and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", token):
                    raise ValueError(f"Invalid axis {token!r}; use names for lengths other than 1")
                if token in seen:
                    raise ValueError(f"Repeated axis {token!r}")
                seen.add(token)
            if group is not None:
                if token == "...":
                    raise ValueError("Parenthesized ellipsis is not supported")
                if token != "1":
                    group.append(token)
            else:
                groups.append(() if token == "1" else (token,))
    if group is not None:
        raise ValueError("Unclosed parenthesis")
    return groups


def _flatten(groups):
    return [axis for group in groups for axis in group]


def _expand_ellipsis(left, right, ndim):
    has_ellipsis = ("...",) in left
    count = ndim - len(left) + int(has_ellipsis)
    if count < 0 or (not has_ellipsis and count != 0):
        raise ValueError(f"Input rank {ndim} does not match the pattern")
    if ("...",) in right and not has_ellipsis:
        raise ValueError("Output ellipsis requires an input ellipsis")
    axes = tuple(f"@{i}" for i in range(count))

    def expand(groups):
        result = []
        for group in groups:
            if group == ("...",):
                result.extend((axis,) for axis in axes)
            else:
                result.append(group)
        return result

    return expand(left), expand(right)


def _infer_sizes(groups, shape, sizes):
    for group, length in zip(groups, shape):
        unknown = [axis for axis in group if axis not in sizes]
        known = math.prod(sizes[axis] for axis in group if axis in sizes)
        if len(unknown) > 1:
            raise ValueError(f"Cannot infer multiple axes {unknown}; provide axis lengths")
        if unknown:
            if known == 0 or length % known:
                raise ValueError(f"Cannot split dimension {length} into axes {group}")
            sizes[unknown[0]] = length // known
        elif known != length:
            raise ValueError(f"Dimension {length} does not match axes {group} (length {known})")


def _reduce_axes(tensor, reduction, positions):
    reducers = {"sum": torch.sum, "mean": torch.mean, "min": torch.amin,
                "max": torch.amax, "prod": torch.prod, "any": torch.any, "all": torch.all}
    if reduction not in reducers:
        raise ValueError(f"Unsupported reduction {reduction!r}; choose {tuple(reducers)}")
    if reduction == "mean" and not tensor.is_floating_point():
        raise ValueError("mean requires a floating-point input")
    if not positions:
        return tensor
    if reduction == "prod":
        # torch.prod accepts one axis; descending order keeps indices valid.
        for position in reversed(positions):
            tensor = torch.prod(tensor, dim=position)
        return tensor
    return reducers[reduction](tensor, dim=positions)


def _apply(tensor, pattern, operation, axes_lengths, reduction=None):
    if not isinstance(pattern, str) or pattern.count("->") != 1:
        raise ValueError("Pattern must contain exactly one '->'")
    assert isinstance(tensor, torch.Tensor), "Expected a torch.Tensor"
    left_text, right_text = pattern.split("->")
    left, right = _parse(left_text), _parse(right_text)
    left, right = _expand_ellipsis(left, right, tensor.ndim)
    input_axes, output_axes = _flatten(left), _flatten(right)
    input_set, output_set = set(input_axes), set(output_axes)
    removed, added = input_set - output_set, output_set - input_set
    if operation == "rearrange" and (removed or added):
        raise ValueError("rearrange must preserve all named axes")
    if operation == "reduce" and added:
        raise ValueError("reduce cannot introduce new axes")
    if operation == "repeat" and removed:
        raise ValueError("repeat cannot remove axes")
    sizes = dict(axes_lengths)  # just rename
    for axis, length in sizes.items():
        if axis not in input_set | output_set:
            raise ValueError(f"Unused axis length {axis!r}")
        if isinstance(length, bool) or not isinstance(length, Integral) or length < 0:
            raise ValueError(f"Axis {axis!r} needs a nonnegative integer length")
    _infer_sizes(left, tensor.shape, sizes)
    missing = added - sizes.keys()
    if missing:
        raise ValueError(f"Provide lengths for new axes: {sorted(missing)}")

    # Decompose physical dimensions into individual named axes.
    tensor = tensor.reshape(tuple(sizes[axis] for axis in input_axes))
    if operation == "reduce":
        positions = tuple(i for i, axis in enumerate(input_axes) if axis in removed)
        tensor = _reduce_axes(tensor, reduction, positions)
    remaining = [axis for axis in input_axes if axis not in removed]
    ordered = [axis for axis in output_axes if axis not in added]
    tensor = tensor.permute(tuple(remaining.index(axis) for axis in ordered))
    if operation == "repeat":
        tensor = tensor.reshape(tuple(1 if axis in added else sizes[axis]
                                      for axis in output_axes))
        tensor = tensor.expand(tuple(sizes[axis] for axis in output_axes))
    # Compose named axes into the requested physical dimensions.
    return tensor.reshape(tuple(math.prod(sizes[axis] for axis in group) for group in right))


def rearrange(tensor, pattern, **axes_lengths):
    """Reorder, split, or merge axes, e.g. 'b c h w -> b (h w) c'."""
    return _apply(tensor, pattern, "rearrange", axes_lengths)


def reduce(tensor, pattern, reduction, **axes_lengths):
    """Reduce axes absent from the output using sum/mean/min/max/prod/any/all."""
    return _apply(tensor, pattern, "reduce", axes_lengths, reduction)


def repeat(tensor, pattern, **axes_lengths):
    """Introduce axes by broadcasting, e.g. 'h w -> h w c', c=3."""
    return _apply(tensor, pattern, "repeat", axes_lengths)
