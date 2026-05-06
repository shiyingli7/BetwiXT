"""Encoders and decoders.

These mirror the scGPT package's split into per-component modules:
    GeneEncoder              — gene id embedding   (token A + B)
    ContinuousValueEncoder   — expression value embedding (token A + B)
    CellTypeMembershipEncoder— marker membership embedding (token B only)
    BatchLabelEncoder        — batch id embedding (decoder conditioning)
    ScaleXEncoder/Decoder    — VAE-style MLP encoder/decoder for the dense view
"""
from typing import Dict

import torch
import torch.nn as nn
from torch.distributions import Normal


def create_norm(norm: str, dim: int) -> nn.Module:
    if norm == "layernorm":
        return nn.LayerNorm(dim)
    if norm == "batchnorm":
        return nn.BatchNorm1d(dim)
    return nn.Identity()


class SimpleBlock(nn.Module):
    """Linear → Norm → ReLU."""

    def __init__(self, input_dim: int, output_dim: int, norm: str):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.norm = create_norm(norm, output_dim)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.fc(x)))


class ScaleXEncoder(nn.Module):
    """VAE-style MLP encoder: x → (mu, var) → z via reparameterisation."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int,
                 num_layers: int, norm: str = "layernorm"):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_d = input_dim if i == 0 else hidden_dim
            self.layers.append(SimpleBlock(in_d, hidden_dim, norm))
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.var = nn.Linear(hidden_dim, latent_dim)

    @staticmethod
    def reparameterize(mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        var = torch.clamp(var, min=1e-6, max=1e3)
        return Normal(mu, var.sqrt()).rsample()

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        for layer in self.layers:
            x = layer(x)
        mu = self.mu(x)
        var = torch.exp(torch.clamp(self.var(x), -10, 10)) + 1e-7
        return {"z": self.reparameterize(mu, var), "mu": mu, "var": var}


class ScaleXDecoder(nn.Module):
    """Symmetric MLP decoder: z → reconstruction."""

    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int, norm: str = "layernorm"):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_d = latent_dim if i == 0 else hidden_dim
            self.layers.append(SimpleBlock(in_d, hidden_dim, norm))
        self.recon = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        for layer in self.layers:
            z = layer(z)
        return {"recon": self.recon(z)}


class GeneEncoder(nn.Module):
    """Gene-id → d_model embedding (with LayerNorm)."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.enc_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc_norm(self.embedding(x))


class ContinuousValueEncoder(nn.Module):
    """Scalar expression value → d_model embedding via 2-layer MLP."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(1, d_model)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.activation(self.linear1(x.unsqueeze(-1)))
        return self.dropout(self.norm(self.linear2(x)))


class CellTypeMembershipEncoder(nn.Module):
    """Per-token marker-membership vector → d_model embedding."""

    def __init__(self, n_celltypes: int, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(n_celltypes, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, membership: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(membership))


class BatchLabelEncoder(nn.Module):
    """Batch id → d_model embedding (used to condition the decoders)."""

    def __init__(self, num_batches: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(num_batches, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, batch_ids: torch.Tensor) -> torch.Tensor:
        return self.norm(self.embedding(batch_ids))
