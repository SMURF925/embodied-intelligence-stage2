import torch

from stage2_5.labs.day12_action_representations import (
    FlowMLP,
    dct_decode,
    dct_encode,
    flow_interpolation,
    orthonormal_dct_matrix,
    uniform_bin_decode,
    uniform_bin_encode,
)


def test_uniform_bins_have_bounded_error() -> None:
    actions = torch.linspace(-1.0, 1.0, 101)
    indices = uniform_bin_encode(actions, num_bins=16)
    decoded = uniform_bin_decode(indices, num_bins=16)
    assert indices.dtype == torch.long
    assert int(indices.min()) == 0
    assert int(indices.max()) == 15
    assert float((decoded - actions).abs().max()) <= 0.0625 + 1e-6


def test_dct_matrix_is_orthonormal() -> None:
    matrix = orthonormal_dct_matrix(8)
    identity = matrix.T @ matrix
    assert torch.allclose(identity, torch.eye(8), atol=1e-5)


def test_dct_round_trip() -> None:
    torch.manual_seed(0)
    sequence = torch.randn(3, 12, 4)
    reconstructed = dct_decode(dct_encode(sequence))
    assert reconstructed.shape == sequence.shape
    assert torch.allclose(reconstructed, sequence, atol=1e-5)


def test_flow_interpolation_endpoints_and_midpoint() -> None:
    x0 = torch.tensor([[0.0, 2.0], [1.0, -1.0], [2.0, 4.0]])
    x1 = torch.tensor([[2.0, 4.0], [5.0, 3.0], [6.0, 8.0]])
    t = torch.tensor([0.0, 0.5, 1.0])
    xt, target = flow_interpolation(x0, x1, t)
    assert torch.allclose(xt[0], x0[0])
    assert torch.allclose(xt[1], (x0[1] + x1[1]) / 2)
    assert torch.allclose(xt[2], x1[2])
    assert torch.allclose(target, x1 - x0)


def test_flow_mlp_shape_and_gradients() -> None:
    torch.manual_seed(0)
    model = FlowMLP(action_dim=3, condition_dim=5)
    prediction = model(torch.randn(7, 3), torch.rand(7), torch.randn(7, 5))
    assert prediction.shape == (7, 3)
    prediction.square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
