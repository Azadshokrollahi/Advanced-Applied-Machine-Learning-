import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes, fine_tune=True):
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    if not fine_tune:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


def build_efficientnet_b0(num_classes, fine_tune=True):
    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)

    if not fine_tune:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    return model


def build_model(model_name, num_classes, fine_tune=True):
    if model_name == "resnet18":
        return build_resnet18(num_classes, fine_tune)

    if model_name == "efficientnet_b0":
        return build_efficientnet_b0(num_classes, fine_tune)

    raise ValueError(f"Unknown model name: {model_name}")
