"""
model.py - DINOv2-based GeoModel

STRATEGY:
    Stage 1 (linear probing): Freeze DINOv2, train only the head
                              Fast (~30 min), sets a strong baseline
    Stage 2 (fine-tuning):    Unfreeze last few DINOv2 blocks
                              Slower (~90 min), refines features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from utils import angular_error_km_torch


def load_dinov2(variant='dinov2_vits14', pretrained=True):
    """
    Load DINOv2 from local torch hub cache.
    variant: 'dinov2_vits14' (22M) | 'dinov2_vitb14' (86M)
    """
    if pretrained:
        # Loads from cache we already downloaded
        model = torch.hub.load(
            'facebookresearch/dinov2',
            variant,
            pretrained=True,
            trust_repo=True,
        )
    else:
        # For offline inference: build architecture without downloading weights
        model = torch.hub.load(
            'facebookresearch/dinov2',
            variant,
            pretrained=False,
            trust_repo=True,
        )
    return model


class GeoModel(nn.Module):
    """
    Vision backbone + 3 heads:
        1. cell_head - classify into geographic cells
        2. xyz_head  - regress 3D unit vector on sphere
        3. conf_head - predict confidence radius
    """

    def __init__(self, n_cells, backbone='dinov2_vits14',
                 pretrained=True, dropout=0.3):
        super().__init__()

        self.n_cells       = n_cells
        self.backbone_name = backbone

        # ----- DINOv2 backbones -----
        if backbone in ('dinov2_vits14', 'dinov2_vitb14'):
            self.backbone = load_dinov2(backbone, pretrained)
            self.is_dinov2 = True
            feat_dim = 384 if backbone == 'dinov2_vits14' else 768

        # ----- ResNet backbones (kept for compatibility) -----
        elif backbone == 'resnet50':
            w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            self.backbone = models.resnet50(weights=w)
            self.backbone.fc = nn.Identity()
            self.is_dinov2 = False
            feat_dim = 2048

        elif backbone == 'resnet34':
            w = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.resnet34(weights=w)
            self.backbone.fc = nn.Identity()
            self.is_dinov2 = False
            feat_dim = 512

        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.feat_dim = feat_dim

        # ----- Shared trunk -----
        # Deeper trunk helps a lot when the backbone is frozen
        self.trunk = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 384),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
        )

        # ----- Three output heads -----
        self.cell_head = nn.Linear(384, n_cells)

        self.xyz_head = nn.Sequential(
            nn.Linear(384, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )

        self.conf_head = nn.Sequential(
            nn.Linear(384, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        print(f"Model: {backbone} (feat_dim={feat_dim}), "
              f"{n_cells} cells, dropout {dropout}")

    def freeze_backbone(self):
        """Stage 1: freeze the whole backbone."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        print("  Backbone FROZEN")

    def unfreeze_backbone(self, last_n_blocks=4):
        """
        Stage 2: unfreeze the last N transformer blocks for fine-tuning.
        For DINOv2-Small there are 12 blocks total.
        """
        if not self.is_dinov2:
            # For ResNet, unfreeze layer4 (the last stage)
            for name, p in self.backbone.named_parameters():
                p.requires_grad = 'layer4' in name or 'layer3' in name
            print("  Backbone: unfroze layer3+layer4 (ResNet)")
            return

        # DINOv2: unfreeze the last N blocks + final norm
        blocks = self.backbone.blocks
        total  = len(blocks)
        cutoff = total - last_n_blocks

        for i, block in enumerate(blocks):
            for p in block.parameters():
                p.requires_grad = (i >= cutoff)

        # Always unfreeze the final layer norm
        for p in self.backbone.norm.parameters():
            p.requires_grad = True

        print(f"  Backbone: unfroze last {last_n_blocks}/{total} blocks")

    def extract_features(self, x):
        """
        Get pooled features from either DINOv2 or ResNet.
        """
        if self.is_dinov2:
            # DINOv2 returns per-patch tokens; we want the CLS token
            # (which is the first token in the output sequence)
            out = self.backbone.forward_features(x)
            # DINOv2 gives us a dict with 'x_norm_clstoken' key
            if isinstance(out, dict):
                feats = out['x_norm_clstoken']
            else:
                feats = out[:, 0]  # CLS token
            return feats
        else:
            return self.backbone(x)

    def forward(self, x):
        feats  = self.extract_features(x)
        hidden = self.trunk(feats)

        cell_logits = self.cell_head(hidden)
        xyz         = F.normalize(self.xyz_head(hidden), dim=-1, eps=1e-8)
        log_radius  = self.conf_head(hidden).squeeze(-1)

        return cell_logits, xyz, log_radius


class GeoLoss(nn.Module):
    """Same as v2 but supports MixUp (soft cell targets)."""

    def __init__(self, w_cell=1.0, w_xyz=0.5, w_conf=0.2,
                 label_smoothing=0.1):
        super().__init__()
        self.w_cell = w_cell
        self.w_xyz  = w_xyz
        self.w_conf = w_conf
        self.label_smoothing = label_smoothing

    def forward(self, cell_logits, pred_xyz, log_radius,
                true_cell, true_xyz):
        # Cell loss (supports soft targets from MixUp)
        if true_cell.dim() == 2:
            log_probs = F.log_softmax(cell_logits, dim=-1)
            cell_loss = -(true_cell * log_probs).sum(dim=-1).mean()
        else:
            cell_loss = F.cross_entropy(
                cell_logits, true_cell,
                label_smoothing=self.label_smoothing
            )

        # XYZ loss (spherical, bounded)
        cos_sim  = torch.sum(pred_xyz * true_xyz, dim=-1)
        xyz_loss = torch.mean(1.0 - cos_sim)

        # Confidence loss (predict log(actual error))
        with torch.no_grad():
            err_km = angular_error_km_torch(pred_xyz, true_xyz)
            target = torch.log1p(err_km)
        conf_loss = F.smooth_l1_loss(log_radius, target)

        total = (self.w_cell * cell_loss +
                 self.w_xyz  * xyz_loss  +
                 self.w_conf * conf_loss)

        return total, {
            'total': total.item(),
            'cell':  cell_loss.item(),
            'xyz':   xyz_loss.item(),
            'conf':  conf_loss.item(),
        }


def build_optimizer(model, backbone_lr=1e-5, head_lr=1e-3,
                    weight_decay=5e-4):
    """
    Different learning rates for backbone vs head.
    When backbone is frozen, only head params are trained.
    """
    backbone_params = [p for n, p in model.named_parameters()
                       if 'backbone' in n and p.requires_grad]
    head_params     = [p for n, p in model.named_parameters()
                       if 'backbone' not in n and p.requires_grad]

    groups = []
    max_lrs = []

    if len(backbone_params) > 0:
        groups.append({'params': backbone_params, 'lr': backbone_lr})
        max_lrs.append(backbone_lr)

    groups.append({'params': head_params, 'lr': head_lr})
    max_lrs.append(head_lr)

    optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
    return optimizer, max_lrs


@torch.no_grad()
def decode_predictions(cell_logits, pred_xyz, log_radius,
                       cell_centers_xyz, top_k=5, alpha=0.7,
                       radius_scale=1.0, temperature=1.0):
    """Same as v2: blend cell classifier + XYZ regressor."""
    probs = torch.softmax(cell_logits / temperature, dim=-1)

    k = min(top_k, probs.shape[1])
    top_p, top_i = torch.topk(probs, k=k, dim=-1)
    top_p = top_p / top_p.sum(dim=-1, keepdim=True)

    centers = cell_centers_xyz[top_i]

    cell_xyz = torch.sum(centers * top_p.unsqueeze(-1), dim=1)
    cell_xyz = F.normalize(cell_xyz, dim=-1, eps=1e-8)

    final_xyz = alpha * cell_xyz + (1.0 - alpha) * pred_xyz
    final_xyz = F.normalize(final_xyz, dim=-1, eps=1e-8)

    radius_km = torch.expm1(log_radius.clamp(max=11.0))
    radius_km = (radius_km * radius_scale).clamp(1.0, 20000.0)

    return final_xyz, radius_km