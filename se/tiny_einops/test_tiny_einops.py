import math

import torch
import pytest
from torch.testing import assert_close

from tiny_einops import rearrange, reduce, repeat


def test_patchify_and_restore():
    image = torch.arange(2 * 3 * 4 * 6).reshape(2, 3, 4, 6)
    patches = rearrange(image, "b c (h p) (w q) -> b (h w) (p q c)", p=2, q=3)
    expected = torch.stack([
        torch.stack([img[:, h:h + 2, w:w + 3].permute(1, 2, 0).ravel()
                  for h in range(0, 4, 2) for w in range(0, 6, 3)])
        for img in image
    ])
    assert_close(patches, expected)
    restored = rearrange(patches, "b (h w) (p q c) -> b c (h p) (w q)",
                         h=2, p=2, q=3, c=3)
    assert_close(restored, image)


def test_local_mean_pooling():
    image = torch.arange(48, dtype=torch.float32).reshape(1, 2, 4, 6)
    actual = reduce(image, "b c (h p) (w q) -> b h w c", "mean", p=2, q=3)
    expected = torch.empty((1, 2, 2, 2))
    for h in range(2):
        for w in range(2):
            expected[0, h, w] = image[0, :, h * 2:h * 2 + 2, w * 3:w * 3 + 3].mean((1, 2))
    assert_close(actual, expected)


@pytest.mark.parametrize("name", ["sum", "mean", "min", "max", "prod", "any", "all"])
def test_reducers(name):
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    reducer = getattr(torch, {"min": "amin", "max": "amax"}.get(name, name))
    assert_close(reduce(x, "b h w -> w", name), reducer(x.flatten(0, 1), dim=0))


def test_repeat_axis_order():
    x = torch.arange(6).reshape(2, 3)
    assert_close(repeat(x, "h w -> (h p) (w q)", p=2, q=3),
                       x.repeat_interleave(2, dim=0).repeat_interleave(3, dim=1))
    assert_close(repeat(x, "h w -> (p h) w", p=2), x.repeat(2, 1))


@pytest.mark.parametrize("name", ["sum", "mean", "min", "max", "prod", "any", "all"])
def test_reduction_without_removed_axes(name):
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    assert_close(reduce(x, "b c -> c b", name), x.T)


@pytest.mark.parametrize("name,message", [
    ("median", "Unsupported reduction"),
    ("mean", "floating-point input"),
])
def test_reduction_validates_without_removed_axes(name, message):
    with pytest.raises(ValueError, match=message):
        reduce(torch.arange(3), "c -> c", name)


@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 4, 3)])
def test_ellipsis(shape):
    x = torch.arange(math.prod(shape)).reshape(shape)
    assert_close(rearrange(x, "... c -> c ..."), torch.moveaxis(x, -1, 0))
    assert_close(reduce(x, "... c -> c", "sum"),
                       x.sum(dim=tuple(range(x.ndim - 1))) if x.ndim > 1 else x)
    assert_close(repeat(x, "... c -> ... c r", r=2), x[..., None].repeat_interleave(2, dim=-1))


def test_scalars_and_unit_axes():
    assert rearrange(torch.ones((1, 1)), "1 () ->").shape == ()
    assert rearrange(torch.tensor(7), "-> 1 1").shape == (1, 1)
    assert_close(rearrange(torch.arange(3), "(c 1) -> () c 1"), torch.arange(3)[None, :, None])
    assert_close(repeat(torch.tensor(7), "-> a", a=3), torch.tensor([7, 7, 7]))
    assert reduce(torch.arange(3), "c ->", "sum") == 3


def test_empty_dimensions():
    assert rearrange(torch.empty((0, 3)), "b c -> (b c)").shape == (0,)
    assert rearrange(torch.empty((0,)), "(b c) -> b c", c=3).shape == (0, 3)
    assert repeat(torch.arange(3), "c -> r c", r=0).shape == (0, 3)


def test_noncontiguous_input_and_autograd():
    leaf = torch.arange(24, dtype=torch.float64, requires_grad=True)
    x = leaf.reshape(2, 3, 4).permute(2, 0, 1)
    assert not x.is_contiguous()
    y = rearrange(x, "w b c -> b (c w)")
    y = repeat(y, "b f -> b f r", r=3)
    y = reduce(y, "b f r -> b", "mean")
    assert y.device == x.device
    assert y.dtype == x.dtype
    assert_close(y, leaf.reshape(2, 12).mean(dim=1))
    y.sum().backward()
    assert_close(leaf.grad, torch.full_like(leaf, 1 / 12))


@pytest.mark.parametrize("name", ["sum", "mean", "min", "max", "prod"])
def test_reduction_gradients(name):
    x = torch.linspace(0.5, 1.5, 24, dtype=torch.float64).reshape(2, 3, 4)
    x.requires_grad_()
    assert torch.autograd.gradcheck(lambda value: reduce(value, "b h w -> h", name), (x,))


def test_integer_sum_and_boolean_reduction():
    x = torch.ones((2, 3), dtype=torch.int32)
    result = reduce(x, "b c -> c", "sum")
    assert result.dtype == torch.int64
    assert_close(result, torch.full((3,), 2, dtype=torch.int64))
    mask = torch.tensor([[True, False], [False, False]])
    assert_close(reduce(mask, "b c -> c", "any"), torch.tensor([True, False]))
    assert_close(reduce(mask, "b c -> c", "all"), torch.tensor([False, False]))


@pytest.mark.parametrize("pattern,shape,lengths", [
    ("a a -> a", (2, 2), {}),
    ("a -> a a", (2,), {}),
    ("a -> b", (2,), {}),
    ("(a b) -> a b", (6,), {}),
    ("(a b) -> a b", (7,), {"b": 3}),
    ("a -> a", (2,), {"a": 3}),
    ("a -> a", (2,), {"unused": 2}),
    ("a -> a", (2,), {"a": -1}),
    ("a -> a", (2,), {"a": True}),
    ("a -> a", (2,), {"a": 2.0}),
    ("a b -> b a", (2,), {}),
    ("a -> ... a", (2,), {}),
    ("... ... -> ...", (2,), {}),
    ("(...) -> ...", (2,), {}),
    ("... -> (...)", (2,), {}),
    ("((a)) -> a", (2,), {}),
    ("(a -> a", (2,), {}),
    ("a) -> a", (2,), {}),
    ("2 -> 2", (2,), {}),
    ("a-b -> a", (2,), {}),
    ("a", (2,), {}),
    ("a -> a -> a", (2,), {}),
    ("1 ->", (2,), {}),
    ("(a b) -> a b", (0,), {"b": 0}),
])
def test_invalid_rearrange(pattern, shape, lengths):
    with pytest.raises(ValueError):
        rearrange(torch.empty(shape), pattern, **lengths)


def test_invalid_operations():
    x = torch.arange(3)
    for fn, pattern, kwargs in [
        (repeat, "a ->", {}),
        (repeat, "a -> a b", {}),
        (reduce, "a -> a b", {"reduction": "sum", "b": 2}),
        (reduce, "a ->", {"reduction": "median"}),
        (reduce, "a ->", {"reduction": "mean"}),
    ]:
        with pytest.raises(ValueError):
            fn(x, pattern, **kwargs)
