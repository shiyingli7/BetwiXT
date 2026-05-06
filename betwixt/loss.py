"""Loss helpers shared by the self-supervised and annotation trainers."""
import torch
import torch.nn.functional as F


def kl_div(mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """Per-batch KL divergence to N(0, I) with diagonal Gaussian posterior."""
    return -0.5 * torch.sum(1 + torch.log(var + 1e-8) - mu.pow(2) - var)


def cosine_alignment(z_a: torch.Tensor, z_b: torch.Tensor, temp: float = 0.5) -> torch.Tensor:
    """Symmetric InfoNCE between paired cells across the two views."""
    z_a_norm = F.normalize(z_a, dim=-1)
    z_b_norm = F.normalize(z_b, dim=-1)
    sim = torch.matmul(z_a_norm, z_b_norm.T) / temp
    labels = torch.arange(len(z_a), device=z_a.device)
    return (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels)) / 2
