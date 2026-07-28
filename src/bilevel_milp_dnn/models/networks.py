"""PyTorch neural network architectures for bilevel optimization."""

from collections import OrderedDict
import torch
import torch.nn as nn

from .layers import PassThroughLayer


class LinModel(nn.Module):
    """Multi-layer Perceptron (MLP) for flux state to objective mapping.

    Dynamically constructs hidden linear layers based on a reduction factor.
    """

    def __init__(
        self,
        input_size: int,
        red_factor: int = 2,
        dropout: float = 0.0,
        dtype: torch.dtype = torch.float64,
    ):
        """Initialize LinModel.

        Parameters
        ----------
        input_size : int
            Dimensionality of input features.
        red_factor : int, default=2
            Factor by which layer size reduces at each stage.
        dropout : float, default=0.0
            Dropout probability after first hidden layer.
        dtype : torch.dtype, default=torch.float64
            PyTorch tensor float data type.
        """
        super().__init__()

        layers = OrderedDict()
        current_size = input_size
        layer_idx = 0

        while current_size // red_factor > 0:
            next_size = current_size // red_factor
            linear = nn.Linear(current_size, next_size, dtype=dtype)
            nn.init.xavier_uniform_(linear.weight)

            if current_size == input_size:
                layers[f"Lin{layer_idx}"] = linear
                if dropout > 0.0:
                    layers[f"Drop{layer_idx}"] = nn.Dropout(p=dropout)
            elif layer_idx % 2 == 0 and next_size // red_factor > 1:
                layers[f"Lin{layer_idx}"] = linear
                layers[f"ReLU{layer_idx}"] = nn.ReLU()
            elif next_size == 1:
                layers[f"Lin{layer_idx}"] = linear
            else:
                layers[f"Lin{layer_idx}"] = linear
                layers[f"ReLU{layer_idx}"] = nn.ReLU()

            current_size = next_size
            layer_idx += 1

        self.encoder = nn.Sequential(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (batch_size, input_size).

        Returns
        -------
        torch.Tensor
            Predicted target scalar/vector of shape (batch_size, 1).
        """
        return self.encoder(x)


class LinModelPassThrough(nn.Module):
    """Neural network with integer/binary state pass-through logic."""

    def __init__(
        self,
        input_size: int,
        int_input_size: int,
        red_factor: int = 2,
        dropout: float = 0.0,
        dtype: torch.dtype = torch.float64,
    ):
        """Initialize LinModelPassThrough.

        Parameters
        ----------
        input_size : int
            Dimensionality of continuous input features.
        int_input_size : int
            Dimensionality of integer/binary state vector.
        red_factor : int, default=2
            Factor by which layer size reduces.
        dropout : float, default=0.0
            Dropout probability.
        dtype : torch.dtype, default=torch.float64
            PyTorch tensor float data type.
        """
        super().__init__()

        init_l = nn.Linear(input_size, int_input_size, dtype=dtype)
        nn.init.xavier_uniform_(init_l.weight)
        self.init_layer = init_l

        self.pass_layer = PassThroughLayer(int_input_size)

        thru_l = nn.Linear(int_input_size, input_size // 2, dtype=dtype)
        nn.init.xavier_uniform_(thru_l.weight)
        self.thru_layer = thru_l

        layers = OrderedDict()
        current_size = input_size // 2
        layer_idx = 0

        while current_size // red_factor > 0:
            next_size = current_size // red_factor
            linear = nn.Linear(current_size, next_size, dtype=dtype)
            nn.init.xavier_uniform_(linear.weight)

            if layer_idx == 0 and dropout > 0.0:
                layers[f"Drop{layer_idx}"] = nn.Dropout(p=dropout)

            if current_size // red_factor == 1:
                layers[f"Lin{layer_idx}"] = linear
            else:
                layers[f"Lin{layer_idx}"] = linear
                layers[f"ReLU{layer_idx}"] = nn.ReLU()

            current_size = next_size
            layer_idx += 1

        self.encoder = nn.Sequential(layers)

    def forward(
        self, x: torch.Tensor, int_states: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass incorporating integer state mask.

        Parameters
        ----------
        x : torch.Tensor
            Continuous flux features (batch_size, input_size).
        int_states : torch.Tensor
            Integer/binary states (batch_size, int_input_size).

        Returns
        -------
        torch.Tensor
            Predicted target tensor (batch_size, 1).
        """
        lin_pass = self.init_layer(x)
        int_pass = self.pass_layer(int_states, lin_pass)
        thru_pass = self.thru_layer(int_pass)
        return self.encoder(thru_pass)
