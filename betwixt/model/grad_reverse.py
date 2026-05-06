"""Gradient-reversal layer + adversarial discriminator for batch correction.

The discriminator predicts batch ID from the cell embedding. Because of the
gradient reversal in the forward pass, the encoder receives the *negative*
gradient of the discriminator's loss — i.e. the encoder is pushed to make z
indistinguishable across batches while the discriminator still learns to tell
them apart on a frozen z. Same trick as scGPT's grad_reverse module.
"""
import torch
import torch.nn as nn
from torch.autograd import Function


class GradReverseFunction(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return GradReverseFunction.apply(x, lambd)


class AdversarialDiscriminator(nn.Module):
    """MLP that predicts batch ID from cell embedding (with optional grad reversal)."""

    def __init__(self, d_model: int, n_cls: int, nlayers: int = 3,
                 reverse_grad: bool = True):
        super().__init__()
        self._decoder = nn.ModuleList()
        for _ in range(nlayers - 1):
            self._decoder.append(nn.Linear(d_model, d_model))
            self._decoder.append(nn.LeakyReLU())
            self._decoder.append(nn.LayerNorm(d_model))
        self.out_layer = nn.Linear(d_model, n_cls)
        self.reverse_grad = reverse_grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.reverse_grad:
            x = grad_reverse(x, lambd=1.0)
        for layer in self._decoder:
            x = layer(x)
        return self.out_layer(x)
