"""
3D U-Net vessel segmentation. Needs PyTorch: pip install microvasc[unet].

Every function and class that runs a network takes device=None, which picks CUDA, then Apple
MPS, then CPU. Pass a device such as 'cpu' to override it.
"""
try:
    import torch
except ImportError as err:
    raise ImportError("microvasc.unet requires PyTorch. Install it with: pip install microvasc[unet]") from err

from ._model import UNet3D

__all__ = ["UNet3D"]
