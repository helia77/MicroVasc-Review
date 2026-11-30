"""
3D U-Net for vessel segmentation.
"""
from typing import Optional, Union

import torch
from torch import nn

from ._device import resolve_device


def _double_conv(in_channels: int, out_channels: int, dropout: float) -> nn.Sequential:
    """Two 3x3x3 convolutions, each followed by ReLU and batch norm, with dropout after the first."""
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.BatchNorm3d(out_channels),
        nn.Dropout3d(dropout),
        nn.Conv3d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.BatchNorm3d(out_channels),
    )


class UNet3D(nn.Module):
    """
    3D U-Net with one input channel and one output channel.

    The defaults give two pooling steps and 16, 32 and 64 channels. The network uses
    3x3x3 convolutions, max pooling by 2, transposed convolutions for upsampling and skip
    connections by concatenation. Each level has two convolutions, each followed by ReLU and
    batch norm, with dropout after the first one.

    `forward` returns logits. Apply `torch.sigmoid` to get vessel probabilities.

    Args:
        base_channels: Channels of the first level. Each pooling step doubles them.
        depth: Number of pooling steps. Each spatial size of the input must be divisible by
            2 ** depth.
        dropout: Dropout3d probability, in [0, 1).
        device: Device for the weights. None picks CUDA, then Apple MPS, then CPU.

    Attributes:
        config: The constructor arguments except `device`, so the same network can be built
            again with `UNet3D(**config)`.

    Raises:
        TypeError: If `base_channels` or `depth` is not an int.
        ValueError: If `base_channels` or `depth` is less than 1, or `dropout` is outside [0, 1).

    Examples:
        >>> import torch
        >>> from microvasc.unet import UNet3D
        >>> model = UNet3D(device="cpu")
        >>> model(torch.zeros(2, 1, 16, 32, 32)).shape
        torch.Size([2, 1, 16, 32, 32])
    """

    def __init__(self, base_channels: int = 16, depth: int = 2, dropout: float = 0.1,
                 device: Optional[Union[str, torch.device]] = None):
        for name, value in (("base_channels", base_channels), ("depth", depth)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if not 0 <= dropout < 1:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        super().__init__()
        self.config = {"base_channels": base_channels, "depth": depth, "dropout": float(dropout)}

        channels = [base_channels * 2 ** i for i in range(depth + 1)]
        # the last encoder block is the bottleneck
        self.encoders = nn.ModuleList(_double_conv(c_in, c_out, dropout)
                                      for c_in, c_out in zip([1] + channels[:-1], channels))
        self.pool = nn.MaxPool3d(2)
        self.ups = nn.ModuleList(nn.ConvTranspose3d(channels[i + 1], channels[i], 2, stride=2)
                                 for i in reversed(range(depth)))
        self.decoders = nn.ModuleList(_double_conv(2 * channels[i], channels[i], dropout)
                                      for i in reversed(range(depth)))
        self.head = nn.Conv3d(channels[0], 1, 1)
        self.to(resolve_device(device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the network.

        Args:
            x: Input of shape (N, 1, D, H, W). D, H and W must be divisible by 2 ** depth.

        Returns:
            Logits of shape (N, 1, D, H, W).

        Raises:
            TypeError: If `x` is not a tensor.
            ValueError: If `x` has the wrong number of dimensions or channels, or a spatial size
                that is not divisible by 2 ** depth.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"input must be a torch.Tensor, got {type(x).__name__}")
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError(f"input must have shape (N, 1, D, H, W), got {tuple(x.shape)}")
        factor = 2 ** self.config["depth"]
        if any(n % factor for n in x.shape[2:]):
            raise ValueError(f"spatial sizes must be divisible by {factor}, got {tuple(x.shape[2:])}")

        skips = []
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoders[-1](x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = decoder(torch.cat([skip, up(x)], dim=1))
        return self.head(x)
