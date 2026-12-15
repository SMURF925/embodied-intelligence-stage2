"""Day 10 lab: discover and intervene on toy latent actions."""

import torch
from torch import Tensor


def render_square(position: Tensor, size: int = 16, square_size: int = 3) -> Tensor:
    """Render one [1,H,W] frame from an integer [row,column] position."""
    # TODO(Day 10): render a square fully inside the canvas.
    frame = torch.zeros(1,size,size )
    half = square_size//2
    row ,col = position[0].item(),position[1].item()
    top = row - half
    left = col - half
    frame[:, top:top + square_size, left:left + square_size] = 1.0

    return frame


def center_of_mass(frame: Tensor) -> Tensor:
    """Return the [row,column] center of mass of a non-empty frame."""
    # TODO(Day 10): compute intensity-weighted coordinates.
    image = frame [0]
    h,w = image.shape

    rows = torch.arange(h, dtype=image.dtype).reshape(h, 1)
    cols = torch.arange(w, dtype=image.dtype).reshape(1, w)

    mass = image.sum()
    row_center = (image * rows).sum() / mass
    col_center = (image * cols).sum() / mass
    result = torch.stack([row_center,col_center])
    return result


def transition_feature(frame: Tensor, next_frame: Tensor) -> Tensor:
    """Return next center minus current center."""
    # TODO(Day 10): extract a two-dimensional displacement feature.
    center = center_of_mass(frame)
    next_center = center_of_mass(next_frame)
    return (next_center-center)



def kmeans(features: Tensor, num_codes: int, iterations: int = 20, seed: int = 0) -> Tensor:
    """Learn centroids [num_codes, feature_dim] without action labels."""
    # TODO(Day 10): initialize deterministically and alternate assign/update.
    generator = torch.Generator().manual_seed(seed)
    first_index = torch.randint(
        features.shape[0],
        (1,),
        generator=generator,
    ).item()

    chosen = [features[first_index]]

    for _ in range(1, num_codes):
        current = torch.stack(chosen)

        distances = (
            features[:, None, :] - current[None, :, :]
        ).square().sum(dim=-1)

        nearest_distances = distances.min(dim=1).values
        next_index = nearest_distances.argmax().item()
        chosen.append(features[next_index])

    centroids = torch.stack(chosen).clone()





    for _ in range(iterations):
        codes = assign_codes(features, centroids)

        for code in range(num_codes):
            members = features[codes == code]

            if members.shape[0] > 0:
                centroids[code] = members.mean(dim=0)
    return centroids



def assign_codes(features: Tensor, centroids: Tensor) -> Tensor:
    """Assign each feature to its nearest centroid."""
    # TODO(Day 10): return nearest-centroid integer IDs.
    features = features[:,None,:]
    centroids = centroids [None,:,:]
    difference = features - centroids
    distance = difference.square().sum(dim=-1)
    codes = distance.argmin(dim=1)

    return codes

def confusion_matrix(
    codes: Tensor,
    actions: Tensor,
    num_codes: int,
    num_actions: int,
) -> Tensor:
    """Count code/action co-occurrences."""
    # TODO(Day 10): build an integer [num_codes,num_actions] matrix.
    flat = codes * num_actions + actions
    counts = torch.bincount(flat , minlength=num_codes*num_actions)
    counts = counts.reshape (num_codes,num_actions)
    return counts


def intervene(position: Tensor, code: int, centroids: Tensor) -> Tensor:
    """Apply one centroid displacement and return a new integer position."""
    # TODO(Day 10): round the selected displacement and add it to position.
    ##根据 code 取 centroids[code]，shape [2]
    #round 成整数位移
    #转换成和 position 相同的 dtype
    #与 position 相加并返回
    movement = centroids[code]
    movement = movement.round()
    movement = movement.to(dtype=position.dtype)
    movement = movement +position
    return movement


def demo() -> None:
    directions = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    features = directions.repeat(20, 1) + 0.02 * torch.randn(80, 2)
    actions = torch.arange(4).repeat(20)
    centroids = kmeans(features, num_codes=4, seed=7)
    codes = assign_codes(features, centroids)
    print("centroids:\n", centroids)
    print("confusion:\n", confusion_matrix(codes, actions, 4, 4))
    for code in range(4):
        print("code", code, "->", intervene(torch.tensor([8, 8]), code, centroids))


if __name__ == "__main__":
    demo()
