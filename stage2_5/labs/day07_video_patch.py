"""Day 7 lab: video tensors, spacetime patches, and a tiny 3D autoencoder."""

import torch
from torch import Tensor, nn


PatchSize = tuple[int, int, int]


def make_moving_square_video(
    batch_size: int = 1,
    frames: int = 8,
    height: int = 32,
    width: int = 32,
    square_size: int = 4,
) -> Tensor:
    """Return a [B,1,T,H,W] video with a square moving to the right."""
    # TODO(Day 7): render one square per frame without changing its area.
    moving = torch.zeros(batch_size,1,frames,height,width)
    top = (height - square_size)//2
    for frame in range(frames):
        left = frame % (width - square_size + 1)
        moving[:,0,frame,top:top+square_size,left:left+square_size] = 1

    return moving





def patchify_3d(video: Tensor, patch_size: PatchSize) -> Tensor:
    """Convert [B,C,T,H,W] into [B,num_patches,patch_volume*C]."""
    # TODO(Day 7): split T/H/W into patch-grid and within-patch axes.
    b, c, t, h, w = video.shape
    pt, ph, pw = patch_size

    nt = t // pt
    nh = h // ph
    nw = w // pw
    video = video.reshape(
        b, c, nt, pt, nh, ph, nw, pw
    )

    video = video.permute(
        0, 2, 4, 6, 1, 3, 5, 7
    )

    tokens = video.reshape(
        b,
        nt * nh * nw,
        c * pt * ph * pw,
    )
    return tokens

def unpatchify_3d(
    tokens: Tensor,
    output_shape: tuple[int, int, int, int, int],
    patch_size: PatchSize,
) -> Tensor:
    """Reverse patchify_3d exactly."""
    # TODO(Day 7): restore [B,C,T,H,W] without changing value order.
    b , c, t ,h ,w  = output_shape
    pt , ph , pw = patch_size
    nt , nh , nw = t //pt , h // ph , w//pw

    tokens = tokens.reshape(
        b,nt,nh,nw,c,pt,ph,pw
    )
    tokens = tokens.permute(
    0, 4, 1, 5, 2, 6, 3, 7
    )
    tokens = tokens.reshape(b,c,t,h,w)
    return tokens


class TinyVideoAutoencoder(nn.Module):
    def __init__(self, channels: int = 1, latent_channels: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(channels, 8, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(8, latent_channels, 4, stride=2, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(latent_channels, 8, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv3d(8, channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, video: Tensor) -> tuple[Tensor, Tensor]:
        # TODO(Day 7): return reconstruction and latent.

        latent = self.encoder(video)
        reconstruction = self.decoder(latent)
        return reconstruction, latent


def demo() -> None:
    video = make_moving_square_video()
    patch_size = (2, 8, 8)
    tokens = patchify_3d(video, patch_size)
    recovered = unpatchify_3d(tokens, tuple(video.shape), patch_size)
    model = TinyVideoAutoencoder()
    reconstruction, latent = model(video)
    print("video:", tuple(video.shape))
    print("tokens:", tuple(tokens.shape))
    print("patch round-trip max error:", (video - recovered).abs().max().item())
    print("latent:", tuple(latent.shape))
    print("reconstruction:", tuple(reconstruction.shape))


if __name__ == "__main__":
    demo()
