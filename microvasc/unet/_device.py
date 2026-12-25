"""
Device selection shared by the microvasc.unet modules.
"""
from typing import Optional, Union

import torch


def resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """
    Pick the torch device to run on.

    Args:
        device: None picks CUDA if available, then Apple MPS, then CPU. A string such as
            'cpu', 'cuda' or 'cuda:1', or a `torch.device`, is used as given.

    Returns:
        The device.

    Raises:
        TypeError: If `device` is not None, a string or a `torch.device`.
        ValueError: If `device` is not a valid device name, or names CUDA or MPS when it is not
            available.

    Examples:
        >>> from microvasc.unet._device import resolve_device
        >>> resolve_device("cpu")
        device(type='cpu')
    """
    if device is None:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if not isinstance(device, (str, torch.device)):
        raise TypeError(f"device must be None, a string or a torch.device, got {type(device).__name__}")
    try:
        device = torch.device(device)
    except RuntimeError as err:
        raise ValueError(f"unknown device {device!r}") from err
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"device {str(device)!r} was asked for, but CUDA is not available")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"device {str(device)!r} was asked for, but only "
                             f"{torch.cuda.device_count()} CUDA device(s) found")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError(f"device {str(device)!r} was asked for, but MPS is not available")
    return device
