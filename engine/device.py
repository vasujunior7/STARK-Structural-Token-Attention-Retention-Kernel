import os
from typing import Optional

import torch


def resolve_device(device: Optional[str] = None) -> str:
    """Pick the device: explicit arg, then $STARK_DEVICE, then cuda:0 if available, else cpu.

    Replaces the old hardcoded "cuda:5", which crashed on any machine with fewer than six GPUs.
    """
    if device:
        return device
    env = os.environ.get("STARK_DEVICE")
    if env:
        return env
    return "cuda:0" if torch.cuda.is_available() else "cpu"
