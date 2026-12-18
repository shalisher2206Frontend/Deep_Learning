"""The two models we compare, plus the frozen version of ResNet18.

1. SmallCNN       - trained from zero (random weights). This is the BASELINE.
2. resnet18 "finetune" - starts from weights learned on ImageNet (1.2M photos),
                    then ALL layers keep learning on banknotes.
3. resnet18 "frozen"   - same start, but only the last layer learns;
                    the rest is a fixed "feature extractor".
"""
import torch.nn as nn
from torchvision import models


def conv_block(in_ch, out_ch):
    """conv -> batch norm -> ReLU -> max pool. Halves the picture size."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),  # looks at 3x3 patches
        nn.BatchNorm2d(out_ch),                              # keeps numbers in a good range
        nn.ReLU(inplace=True),                               # keeps only positive signals
        nn.MaxPool2d(2),                                     # 224 -> 112 -> 56 -> 28 -> 14
    )


class SmallCNN(nn.Module):
    """4 conv blocks, then global average pooling, dropout and one linear layer."""

    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)      # 256x14x14 -> 256x1x1 (average of each map)
        self.dropout = nn.Dropout(dropout)       # randomly switches off 30% of values in training
        self.fc = nn.Linear(256, num_classes)    # 256 numbers -> one score per class

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)                        # raw scores ("logits"), no softmax here


def build_model(name, num_classes, pretrained=True):
    """name is one of: 'scratch', 'finetune', 'frozen'."""
    if name == "scratch":
        return SmallCNN(num_classes)

    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    if name == "frozen":
        for p in model.parameters():
            p.requires_grad = False   # these weights will not change

    # Replace the last layer: ImageNet has 1000 classes, we have 6.
    # A new layer is trainable by default, also in the frozen model.
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    if name not in ("finetune", "frozen"):
        raise ValueError(f"unknown model name: {name}")
    return model


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
