"""Custom neural network layers for PyTorch."""

import torch
import torch.nn as nn
from typing import Optional


class PassThroughLayer(nn.Module):
    """Pass-through layer applying binary/integer mask multiplication.

    Multiplies the input tensor by a binary/integer state mask.
    """

    def __init__(self, input_size: int):

        super().__init__()
        self.input_size = input_size
        self.mask: Optional[torch.Tensor] = None

    def forward(self, mask: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Forward pass multiplying input tensor by mask.

        Parameters
        ----------
        mask : torch.Tensor
            Binary or integer state mask.
        x : torch.Tensor
            Input feature tensor.

        Returns
        -------
        torch.Tensor
            Element-wise product of input and mask.
        """
        self.mask = mask
        return torch.mul(x, mask)
