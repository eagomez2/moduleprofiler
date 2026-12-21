import pytest
import torch
import torch.nn as nn
from moduleprofiler.ops import get_default_ops_map


def _windows(in_size: int, out_size: int) -> list:
    # Window bounds as computed by PyTorch's adaptive pooling kernels
    return [
        (i * in_size // out_size, -((-(i + 1) * in_size) // out_size))
        for i in range(out_size)
    ]


@pytest.mark.parametrize(
        "batch_size, num_channels, in_features, out_features", [
            # Unbatched input
            (None, 3, 8, 1),
            (None, 3, 8, 4),

            # Windows of equal size
            (2, 4, 12, 3),

            # Windows of different size that overlap
            (2, 4, 10, 4),
            (1, 2, 5, 3),

            # More outputs than inputs
            (2, 2, 3, 5)
        ]
)
def test_adaptiveavgpool1d_ops(
    batch_size: int,
    num_channels: int,
    in_features: int,
    out_features: int
) -> None:
    size = (num_channels, in_features)
    x = torch.rand(size if batch_size is None else (batch_size, *size))
    net = nn.AdaptiveAvgPool1d(out_features)
    y = net(x)

    # Brute force: average every window, counting one op per element
    windows = _windows(in_features, out_features)
    y_manual = torch.stack(
        [x[..., a:b].mean(dim=-1) for a, b in windows], dim=-1
    )
    assert torch.allclose(y, y_manual)

    expected_ops = (
        (1 if batch_size is None else batch_size) * num_channels
        * sum(b - a for a, b in windows)
    )
    ops_fn = get_default_ops_map()[nn.AdaptiveAvgPool1d]
    assert ops_fn(net, (x,), y) == expected_ops


@pytest.mark.parametrize(
        "batch_size, num_channels, in_size, out_size", [
            (None, 3, (8, 6), (1, 1)),
            (2, 4, (12, 9), (3, 3)),
            (2, 4, (10, 7), (4, 3)),
            (1, 2, (3, 5), (5, 2))
        ]
)
def test_adaptiveavgpool2d_ops(
    batch_size: int,
    num_channels: int,
    in_size: tuple,
    out_size: tuple
) -> None:
    size = (num_channels, *in_size)
    x = torch.rand(size if batch_size is None else (batch_size, *size))
    net = nn.AdaptiveAvgPool2d(out_size)
    y = net(x)

    rows = _windows(in_size[0], out_size[0])
    cols = _windows(in_size[1], out_size[1])
    y_manual = torch.stack([
        torch.stack(
            [x[..., a:b, c:d].mean(dim=(-2, -1)) for c, d in cols], dim=-1
        )
        for a, b in rows
    ], dim=-2)
    assert torch.allclose(y, y_manual)

    expected_ops = (
        (1 if batch_size is None else batch_size) * num_channels
        * sum((b - a) * (d - c) for a, b in rows for c, d in cols)
    )
    ops_fn = get_default_ops_map()[nn.AdaptiveAvgPool2d]
    assert ops_fn(net, (x,), y) == expected_ops


def test_adaptive_pool_ops_map() -> None:
    # Every adaptive pooling module has an ops function, and max pooling
    # modules use the max pooling count
    ops_map = get_default_ops_map()
    assert ops_map[nn.AdaptiveMaxPool1d] is ops_map[nn.MaxPool1d]
    assert ops_map[nn.AdaptiveMaxPool2d] is ops_map[nn.MaxPool2d]
    assert ops_map[nn.AdaptiveAvgPool2d] is not ops_map[nn.MaxPool2d]
