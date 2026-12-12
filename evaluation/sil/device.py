# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Resolve the device used by LeRobot evaluation."""

import torch


def resolve_device(requested: str) -> str:
    """Return ``cuda`` or ``mps`` when requested and available, else ``cpu``."""
    if requested == "cuda" and torch.cuda.is_available():
        return "cuda"
    if requested in ("cuda", "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
