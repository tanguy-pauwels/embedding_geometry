from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import resnet18


class SimCLR(nn.Module):
    def __init__(self, h_dim: int = 512, z_dim: int = 128, projection_hidden_dim: int = 512):
        super().__init__()
        backbone = resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.to_h = nn.Identity() if features == h_dim else nn.Linear(features, h_dim)
        self.projector = nn.Sequential(
            nn.Linear(h_dim, projection_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_hidden_dim, z_dim),
        )
        self.h_dim = h_dim
        self.z_dim = z_dim

    def encode(self, images: Tensor) -> tuple[Tensor, Tensor]:
        h = self.to_h(self.backbone(images))
        return h, F.normalize(self.projector(h), dim=1)

    def forward(self, images: Tensor) -> Tensor:
        return self.encode(images)[1]


def build_model(config: dict) -> SimCLR:
    model = config["model"]
    if model["backbone"] != "resnet18_cifar":
        raise ValueError(f"Unsupported backbone: {model['backbone']}")
    return SimCLR(
        h_dim=int(model["h_dim"]),
        z_dim=int(model["z_dim"]),
        projection_hidden_dim=int(model["projection_hidden_dim"]),
    )
