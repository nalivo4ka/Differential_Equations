from typing import List

import torch
import torch.nn as nn


class PINN(nn.Module):
    """Fully-connected network with Tanh activations mapping t -> x(t)."""

    def __init__(self, hidden_dims: List[int]) -> None:
        """
        Args:
            hidden_dims: sequence of hidden layer widths
        """
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = 1
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.Tanh()])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self._net = nn.Sequential(*layers)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: time values, shape (N,)
        Returns:
            predicted displacement, shape (N,)
        """
        return self._net(t.view(-1, 1)).squeeze(-1)
