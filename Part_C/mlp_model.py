"""
Task 4: MLP intrusion detector.

A small, explicit MLP with configurable hidden layers, ReLU activations and
dropout. Outputs a single raw logit (no sigmoid) so it pairs directly with
nn.BCEWithLogitsLoss(pos_weight=...), which is numerically more stable than
Sigmoid + BCELoss.
"""

from typing import Sequence

import torch
import torch.nn as nn


class MLPClassifier(nn.Module):
    """
    Fully connected binary classifier.

    Parameters
    ----------
    input_dim : int
        Number of input features (set this from X_train.shape[1] once the
        real, preprocessed data from Task 2 is available).
    hidden_dims : sequence of int
        Width of each hidden layer, e.g. (128, 64) gives two hidden layers.
        The assignment requires at least two hidden layers.
    dropout : float
        Dropout probability applied after every hidden layer's activation.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.3,
    ):
        super().__init__()
        if len(hidden_dims) < 2:
            raise ValueError(
                "The assignment requires at least two hidden layers; "
                f"got hidden_dims={hidden_dims!r}."
            )

        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            prev_dim = h
        # Final layer: single logit for binary classification.
        layers.append(nn.Linear(prev_dim, 1))

        self.net = nn.Sequential(*layers)
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits of shape (batch_size,)."""
        return self.net(x).squeeze(-1)

    def num_parameters(self) -> int:
        """Total trainable parameter count, for the report (Task 4, step 6)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick sanity check.
    model = MLPClassifier(input_dim=70, hidden_dims=(128, 64), dropout=0.3)
    dummy = torch.randn(32, 70)
    out = model(dummy)
    print("Output shape:", out.shape)  # expect (32,)
    print("Trainable parameters:", model.num_parameters())
