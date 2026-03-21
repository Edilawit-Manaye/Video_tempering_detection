"""CNN-LSTM: pretrained ResNet18 per frame -> LSTM (trained from scratch) -> FC -> binary."""
import torch
import torch.nn as nn
from torchvision.models import resnet18

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

try:
    from torchvision.models import ResNet18_Weights
    _WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
except ImportError:
    _WEIGHTS = "IMAGENET1K_V1"


def _load_backbone():
    if hasattr(_WEIGHTS, "DEFAULT"):
        return resnet18(weights=_WEIGHTS)
    try:
        return resnet18(weights=_WEIGHTS)
    except Exception:
        return resnet18(pretrained=True)


class CNNLSTM(nn.Module):
    def __init__(self, num_classes=2, dropout=0.5, hidden_size=256, num_layers=1, img_size=224):
        super().__init__()
        backbone = _load_backbone()
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.feature_dim = 512
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # x: (B, T, C, H, W) in [0,1]
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std
        feat = self.backbone(x)
        feat = feat.view(B, T, -1)
        out, _ = self.lstm(feat)
        last = out[:, -1, :]
        return self.fc(last)


if __name__ == "__main__":
    m = CNNLSTM(num_classes=2, dropout=0.5)
    x = torch.randn(2, 10, 3, 224, 224)
    y = m(x)
    print(y.shape)
