import torch

from stage2_5.labs.day10_latent_action import (
    assign_codes,
    center_of_mass,
    confusion_matrix,
    intervene,
    kmeans,
    render_square,
    transition_feature,
)


def test_render_and_center_of_mass() -> None:
    frame = render_square(torch.tensor([5, 7]), size=16, square_size=3)
    assert frame.shape == (1, 16, 16)
    assert frame.sum() == 9
    assert torch.allclose(center_of_mass(frame), torch.tensor([5.0, 7.0]))


def test_transition_feature_recovers_displacement() -> None:
    first = render_square(torch.tensor([5, 7]))
    second = render_square(torch.tensor([6, 5]))
    assert torch.allclose(transition_feature(first, second), torch.tensor([1.0, -2.0]))


def test_kmeans_separates_four_directions() -> None:
    torch.manual_seed(0)
    directions = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    features = directions.repeat_interleave(20, dim=0) + 0.01 * torch.randn(80, 2)
    centroids = kmeans(features, 4, iterations=30, seed=1)
    codes = assign_codes(directions, centroids)
    assert codes.unique().numel() == 4


def test_confusion_matrix_counts_all_samples() -> None:
    codes = torch.tensor([0, 0, 1, 1, 1])
    actions = torch.tensor([1, 1, 0, 0, 1])
    matrix = confusion_matrix(codes, actions, 2, 2)
    assert torch.equal(matrix, torch.tensor([[0, 2], [2, 1]]))


def test_intervention_uses_selected_centroid() -> None:
    centroids = torch.tensor([[-1.0, 0.0], [0.0, 1.0]])
    position = torch.tensor([8, 8])
    assert torch.equal(intervene(position, 0, centroids), torch.tensor([7, 8]))
    assert torch.equal(intervene(position, 1, centroids), torch.tensor([8, 9]))
