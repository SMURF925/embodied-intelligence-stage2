"""Day 12: three small continuous-action representations."""

from __future__ import annotations

import math

import torch
from torch import nn


def uniform_bin_encode(
    actions: torch.Tensor,
    num_bins: int,
    minimum: float = -1.0,
    maximum: float = 1.0,
) -> torch.Tensor:
    """Map continuous actions to integer bin indices."""
    # TODO: clamp actions, compute the bin width, and return long indices.
    width = (maximum - minimum )/num_bins
    actions = actions.clamp(min=minimum,max=maximum)
    indices = torch.floor((actions - minimum )/ width)
    indices = indices.long()
    indices = indices.clamp(0 , num_bins -1 )
    return indices



def uniform_bin_decode(
    indices: torch.Tensor,
    num_bins: int,
    minimum: float = -1.0,
    maximum: float = 1.0,
) -> torch.Tensor:
    """Decode each index to the center of its bin."""
    # TODO: convert indices to floating point bin centers.
    width = (maximum - minimum)/num_bins
    action = (indices.float() + 0.5) * width + minimum
    return action


def orthonormal_dct_matrix(length: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return an orthonormal DCT-II matrix with shape (length, length)."""
    # TODO: implement C[k, n] = scale(k) * cos(pi / N * (n + 0.5) * k).
    k = torch.arange(length,dtype=dtype).reshape(length,1)
    n = torch.arange(length,dtype=dtype).reshape(1,length)
    angles = math.pi/length* (n+0.5)*k
    value = torch.cos(angles)
    scale = torch.full ((length,),
                        math.sqrt(2/length),
                        dtype=dtype)
    scale[0] = math.sqrt(1/length)
    return value*scale.reshape(length,1)



def dct_encode(sequence: torch.Tensor) -> torch.Tensor:
    """Apply DCT over the second-to-last (time) dimension."""
    # sequence shape: (..., time, action_dim)
    # TODO: create the DCT matrix on the same device and apply it.
    time = sequence.shape[-2]
    matrix = orthonormal_dct_matrix(time,dtype=sequence.dtype)
    matrix = matrix.to(device=sequence.device)
    return matrix@sequence

def dct_decode(coefficients: torch.Tensor) -> torch.Tensor:
    """Invert dct_encode using the transpose of the orthonormal matrix."""
    # TODO: use C.T because an orthonormal matrix satisfies C.T @ C = I.
    time = coefficients.shape[-2]
    matrix  = orthonormal_dct_matrix(time,dtype=coefficients.dtype)
    matrix = matrix.to(device=coefficients.device)
    return matrix.T @ coefficients


def flow_interpolation(
    x0: torch.Tensor,
    x1: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the point xt and constant target velocity from x0 to x1."""
    # TODO: expand t until it broadcasts over x0, then calculate xt and target.
    while t.ndim < x0.ndim:
        t = t.unsqueeze(-1)
    target = x1 - x0
    xt = x0 + t*target
    return  xt,target


class FlowMLP(nn.Module):
    """A tiny conditional velocity predictor."""

    def __init__(self, action_dim: int, condition_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim + condition_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        # TODO: make t shape (batch, 1), concatenate inputs, and predict velocity.
        t = t.unsqueeze(-1)
        inputs = torch.cat ( [xt,t,condition],dim=-1)
        return self.net(inputs)


def main() -> None:
    torch.manual_seed(12)
    actions = torch.tensor([-0.9, -0.1, 0.2, 0.95])
    indices = uniform_bin_encode(actions, num_bins=8)
    decoded = uniform_bin_decode(indices, num_bins=8)
    print("bin indices:", indices)
    print("decoded actions:", decoded)
    print("max bin error:", float((decoded - actions).abs().max()))

    time = torch.linspace(0, 2 * math.pi, 16)
    trajectory = torch.stack((torch.sin(time), torch.cos(time)), dim=-1)
    coefficients = dct_encode(trajectory)
    reconstructed = dct_decode(coefficients)
    print("DCT round-trip max error:", float((reconstructed - trajectory).abs().max()))

    x0 = torch.randn(4, 2)
    x1 = torch.randn(4, 2)
    t = torch.rand(4)
    xt, target = flow_interpolation(x0, x1, t)
    model = FlowMLP(action_dim=2, condition_dim=3)
    prediction = model(xt, t, torch.randn(4, 3))
    loss = (prediction - target).square().mean()
    loss.backward()
    print("flow prediction shape:", tuple(prediction.shape))
    print("flow loss:", float(loss))


if __name__ == "__main__":
    main()
