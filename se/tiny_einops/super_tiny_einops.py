
import math
import re
from typing import Literal

import torch

__all__ = ["rearrange", "reduce", "repeat"]

Groups = list[tuple[str, ...]]


def parse(expression: str) -> Groups:
    groups, group = [], None
    tokens = re.findall(r"\.\.\.|[A-Za-z][A-Za-z0-9_]*|[0-9]+|\S", expression)
    for token in tokens:
        if token == "(":
            group = []
        elif token == ")":
            assert group is not None
            groups.append(tuple(group))
            group = None
        else:
            if group is None:
                groups.append((token,))
            else:
                group.append(token)

    return groups


def _expand(groups: Groups, axes: list[tuple[str]]) -> Groups:
    expand_groups = []
    for group in groups:
        expand_groups.extend(axes if group == ("...",) else group)
    return expand_groups


def expand_ellipsis(left: Groups, right: Groups, ndim: int) -> tuple[Groups, Groups]:
    has_ellipsis = ("...",) in left
    if not has_ellipsis:
        return left, right
    assert left.count(("...",)) == 1
    unknown = ndim - (len(left) - 1)
    assert unknown >= 0
    axes = [(f"@{i}",) for i in range(unknown)]
    return _expand(left, axes), _expand(right, axes)


def flatten(groups: Groups) -> list[str]:
    flat_groups = []
    for group in groups:
        flat_groups.extend(group if isinstance(group, tuple) else (group,))
    return flat_groups


def infer_shapes(left: Groups, shape, axes_sizes: dict):
    # inplace update axes_sizes
    assert len(left) == len(shape)
    for name, group_shape in zip(left, shape):
        unknown = [x for x in name if x not in axes_sizes]
        known_size = math.prod([axes_sizes[x] for x in name if x in axes_sizes])
        assert len(unknown) <= 1
        if unknown:
            assert group_shape % known_size == 0
            axes_sizes[unknown[0]] = group_shape // known_size

    return axes_sizes


def reduce_axes(tensor, reduction: str, dim: tuple[int]) -> torch.Tensor:
    reducers = {
        "sum": torch.sum, "mean": torch.mean,
        "min": torch.amin, "max": torch.amax,
    }
    if not dim:
        return tensor
    return reducers[reduction](tensor, dim=dim)


def apply(
    tensor: torch.Tensor,
    pattern: str,
    operation: Literal["rearrange", "reduce", "repeat"],
    axes_sizes: dict,
    reduction=None
) -> torch.Tensor:
    left, right = pattern.split("->")
    left, right = parse(left), parse(right)
    left, right = expand_ellipsis(left, right, tensor.ndim)
    flat_left, flat_right = flatten(left), flatten(right)
    left_set, right_set = set(flat_left), set(flat_right)
    remain = left_set & right_set
    removed, added = left_set - right_set, right_set - left_set
    if operation == "rearrange" and (removed or added):
        raise ValueError("rearrange must preserve all named axes")
    if operation == "reduce" and added:
        raise ValueError("reduce cannot introduce new axes")
    if operation == "repeat" and removed:
        raise ValueError("repeat cannot remove axes")
    infer_shapes(left, tensor.shape, axes_sizes)

    tensor = tensor.reshape(tuple(axes_sizes[x] for x in flat_left))
    if operation == "reduce":
        assert reduction
        dims = tuple(i for i, x in enumerate(flat_left) if x in removed)
        tensor = reduce_axes(tensor, reduction, dims)

    left_remain = [x for x in flat_left if x in remain]
    right_remain = [x for x in flat_right if x in remain]
    tensor = tensor.permute(tuple(left_remain.index(x) for x in right_remain))
    if operation == "repeat":
        tensor = tensor.reshape(tuple(1 if x in added else axes_sizes[x] for x in flat_right))
        tensor = tensor.expand(tuple(axes_sizes[x] for x in flat_right))
    tensor = tensor.reshape(tuple(math.prod(axes_sizes[x] for x in g) for g in right))
    return tensor


def rearrange(tensor, pattern, **axes):
    return apply(tensor, pattern, "rearrange", axes)


def reduce(tensor, pattern, reduction, **axes):
    return apply(tensor, pattern, "reduce", axes, reduction)


def repeat(tensor, pattern, **axes):
    return apply(tensor, pattern, "repeat", axes)
