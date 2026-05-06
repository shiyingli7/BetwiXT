"""BetwiXT — dual-view BiXT model for single-cell representation learning.

A self-supervised model that learns cell embeddings from two complementary views
(highly-variable genes + curated marker genes) coupled by bidirectional cross-
attention. Inspired by scGPT's package layout.

Public API
----------
Model:
    HybridDualViewBiXT       — full self-supervised model
    HybridDualViewBiXTAnnot  — variant with classification head (annotation)
    AdversarialDiscriminator — DAB head (gradient-reversal)

Tokenizer:
    build_local_vocab
    build_celltype_vocab
    build_marker_membership_matrix

Data:
    DualViewDataset

Trainer:
    train_model              — self-supervised pretraining
    train_classifier         — classifier finetuning on top of trained backbone
    encode                   — extract z_fused / z_a_pre / z_b_pre

Loss:
    kl_div, cosine_alignment

Utils:
    set_seed, best_clustering, get_resolutions
"""

__version__ = "0.1.0"

import logging
import sys

logger = logging.getLogger("BetwiXT")
if not logger.hasHandlers() or len(logger.handlers) == 0:
    logger.propagate = False
    logger.setLevel(logging.INFO)
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter(
        "%(name)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(_h)

from . import model, tokenizer, data, utils
from .model import (
    HybridDualViewBiXT,
    HybridDualViewBiXTAnnot,
    AdversarialDiscriminator,
)
from .tokenizer import (
    build_local_vocab,
    build_celltype_vocab,
    build_marker_membership_matrix,
)
from .data import DualViewDataset
from .loss import kl_div, cosine_alignment
from .trainer import train_model, train_classifier, encode
from .utils import set_seed, best_clustering, get_resolutions
