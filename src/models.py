import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet50_Weights


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha: float):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x, alpha: float = None):
        a = self.alpha if alpha is None else alpha
        return GradientReversalFunction.apply(x, a)


class ResNet50OpenSetModel(nn.Module):
    """
    ResNet50 backbone with:
      - 512-D discriminative bottleneck feature layer (for Prototypes, Mahalanobis, CORAL, MMD, DANN)
      - 128-D L2-normalized contrastive projection head (for Supervised Contrastive Learning)
      - Linear classifier head (for Cross-Entropy, MSP, Energy, OpenMax)
      - Domain discriminator with Gradient Reversal Layer (for DANN)
    """

    def __init__(
        self,
        num_classes: int = 3,
        feat_dim: int = 512,
        proj_dim: int = 128,
        dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Expose backbone stages cleanly for Grad-CAM on layer4
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool

        self.feat_head = nn.Sequential(
            nn.Linear(2048, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim // 2, proj_dim),
        )
        self.classifier = nn.Linear(feat_dim, num_classes)

        # Learnable normalized class prototypes in feat_dim space
        self.prototypes = nn.Parameter(torch.randn(num_classes, feat_dim))
        nn.init.xavier_uniform_(self.prototypes)

        # Domain discriminator for DANN
        self.grl = GradientReversalLayer(alpha=1.0)
        self.domain_discriminator = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, 2),
        )

    def forward_backbone(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def forward(self, x: torch.Tensor, grl_alpha: float = 1.0):
        conv_map = self.forward_backbone(x)
        pooled = torch.flatten(self.avgpool(conv_map), 1)  # (B, 2048)
        feat = self.feat_head(pooled)                      # (B, 512)
        feat_norm = F.normalize(feat, dim=1)
        proj = F.normalize(self.proj_head(feat), dim=1)    # (B, 128)
        logits = self.classifier(feat)                     # (B, K)

        proto_norm = F.normalize(self.prototypes, dim=1)
        proto_cos = torch.matmul(feat_norm, proto_norm.t())  # (B, K)

        rev_feat = self.grl(feat, alpha=grl_alpha)
        domain_logits = self.domain_discriminator(rev_feat)

        return {
            "conv_map": conv_map,
            "pooled": pooled,
            "feat": feat,
            "feat_norm": feat_norm,
            "proj": proj,
            "logits": logits,
            "proto_cos": proto_cos,
            "domain_logits": domain_logits,
        }

