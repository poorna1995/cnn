# src/model.py
import torch.nn as nn
import torchvision.models as models
import torch

def build_model(num_classes=10, pretrained=True, device='cpu'):
    # transfer learning: resnet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    # replace final fc
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model.to(device)
