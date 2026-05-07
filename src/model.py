import torch
import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    def __init__(self, num_outputs: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_outputs),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def _weights_or_none(model_name: str, pretrained: bool):
    if not pretrained:
        return None
    try:
        if model_name == "resnet18":
            return models.ResNet18_Weights.DEFAULT
        if model_name == "mobilenet_v2":
            return models.MobileNet_V2_Weights.DEFAULT
        if model_name == "efficientnet_b0":
            return models.EfficientNet_B0_Weights.DEFAULT
    except AttributeError:
        return "DEFAULT"
    return None


def create_model(model_name: str = "efficientnet_b0", pretrained: bool = True, num_outputs: int = 1):
    model_name = model_name.lower()

    if model_name == "simple_cnn":
        return SimpleCNN(num_outputs=num_outputs)

    if model_name == "resnet18":
        weights = _weights_or_none(model_name, pretrained)
        model = models.resnet18(weights=weights) if weights is not None else models.resnet18(pretrained=pretrained)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_outputs)
        return model

    if model_name == "mobilenet_v2":
        weights = _weights_or_none(model_name, pretrained)
        model = models.mobilenet_v2(weights=weights) if weights is not None else models.mobilenet_v2(pretrained=pretrained)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_outputs)
        return model

    if model_name == "efficientnet_b0":
        weights = _weights_or_none(model_name, pretrained)
        model = models.efficientnet_b0(weights=weights) if weights is not None else models.efficientnet_b0(pretrained=pretrained)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_outputs)
        return model

    raise ValueError(
        f"Unknown model: {model_name}. Supported: simple_cnn, resnet18, mobilenet_v2, efficientnet_b0"
    )
