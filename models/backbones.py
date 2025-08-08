import torch.nn as nn
from torchvision.models import resnet18, resnet34, efficientnet_b0

class SonoNetBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = resnet18(pretrained=True)
        self.layers = []
        
        self.layers.append(nn.Sequential(*list(self.model.children())[:4]))
        self.layers.append(self.model.layer1)
        self.layers.append(self.model.layer2)
        self.layers.append(self.model.layer3)
        self.layers.append(self.model.layer4)
    
    def forward(self, x):
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return features

def get_backbone(name):
    backbones = {
        'sononet': SonoNetBackbone(),
        'resnet18': resnet18(pretrained=True),
        'resnet34': resnet34(pretrained=True),
        'efficientnet': efficientnet_b0(pretrained=True)
    }
    return backbones[name]