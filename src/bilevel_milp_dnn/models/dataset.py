"""Dataset utilities for Bilevel MILP DNN models."""

from typing import Optional, Union, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


class BilevelDataset(Dataset):
    """PyTorch Dataset for bilevel optimization sample points and labels."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        int_features: Optional[np.ndarray] = None,
        dtype: torch.dtype = torch.float64,
    ):
        """Initialize BilevelDataset.

        Parameters
        ----------
        features : np.ndarray
            Continuous features array of shape (N, D_continuous).
        labels : np.ndarray
            Target labels array of shape (N,) or (N, 1).
        int_features : np.ndarray, optional
            Integer state features array of shape (N, D_integer).
        dtype : torch.dtype, default=torch.float64
            PyTorch tensor datatype.
        """
        self.features = torch.tensor(features, dtype=dtype)
        if labels.ndim == 1:
            self.labels = torch.tensor(labels, dtype=dtype).unsqueeze(1)
        else:
            self.labels = torch.tensor(labels, dtype=dtype)

        if int_features is not None:
            self.int_features = torch.tensor(int_features, dtype=dtype)
        else:
            self.int_features = None

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(
        self, idx: int
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        if self.int_features is not None:
            return self.features[idx], self.int_features[idx], self.labels[idx]
        return self.features[idx], self.labels[idx]
