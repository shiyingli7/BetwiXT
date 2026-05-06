# BetwiXT

Dual-view BiXT model for single-cell representation learning, refactored from
the `script/17.0*` and `script_hlca/01.hlca_*` research scripts into a reusable
package laid out in the same style as scGPT.

```
betwixt/
├── data/                # DualViewDataset
├── model/
│   ├── components.py    # GeneEncoder, ContinuousValueEncoder, ScaleX(Encoder|Decoder),
│   │                    #   CellTypeMembershipEncoder, BatchLabelEncoder
│   ├── attention.py     # BiXTBlock, BiXTCrossAttention, SelfAttention, DropPath, Mlp
│   ├── grad_reverse.py  # GradReverseFunction, AdversarialDiscriminator
│   ├── model.py         # HybridDualViewBiXT          (self-supervised)
│   └── annotation.py    # HybridDualViewBiXTAnnot     (+ classification head)
├── tokenizer/           # build_local_vocab, build_marker_membership_matrix, ...
├── loss.py              # kl_div, cosine_alignment
├── trainer.py           # train_model, train_classifier, encode
└── utils/               # set_seed, best_clustering, get_resolutions
```

## Quick start

```python
import betwixt as bx
from torch.utils.data import DataLoader, Subset

vocab        = bx.build_local_vocab(adata.var_names)
ct_vocab     = bx.build_celltype_vocab(marker_map)
membership_b = bx.build_marker_membership_matrix(marker_gene_names, marker_map, ct_vocab)

ds = bx.DualViewDataset(Xa, Xb, ids_a, ids_b, membership_b, batch_labels,
                         n_tokens=32, gene_dropout=0.15, training=True)
train_loader = DataLoader(Subset(ds, train_idx), batch_size=128, shuffle=True)
test_loader  = DataLoader(Subset(ds, test_idx),  batch_size=128)

model = bx.HybridDualViewBiXT(
    vocab_size=len(vocab), x_dim_a=Xa.shape[1], x_dim_b=Xb.shape[1],
    n_celltypes=len(ct_vocab), num_batches=num_batches,
    d_model=64, dim_attn=64, nhead=8,
    n_intra_layers=1, n_cross_layers=2,
    enc_hid=512, enc_layers=2, dec_hid=512, dec_layers=2, fuse_mode="gated",
)

model = bx.train_model(model, train_loader, test_loader,
                        n_epoch=150, lr=5e-4, beta=0.01, lambda_align=1.0)

embeddings = bx.encode(model, DataLoader(ds, batch_size=128, shuffle=False))
```

## Annotation finetuning

```python
from betwixt.model import (
    HybridDualViewBiXTAnnot, ClassificationHead, MarkerAwareClassificationHead,
)

# (a) plain MLP head
head = ClassificationHead(d_model=64, n_celltypes=n_ct)

# (b) marker-aware head: MLP logits + alpha * (marker_expr @ membership)
import torch
membership_full = torch.from_numpy(marker_membership_full).float()
head = MarkerAwareClassificationHead(d_model=64, n_celltypes=n_ct,
                                      membership=membership_full)

annot = HybridDualViewBiXTAnnot(model, head, freeze_backbone=True)
annot = bx.train_classifier(
    annot, train_loader, val_loader,
    celltype_labels_train, celltype_labels_val,
    marker_expr_train=marker_expr_array,    # only needed for marker-aware head
    marker_expr_val=marker_expr_array,
    n_epoch=30, lr=1e-3,
)
```
