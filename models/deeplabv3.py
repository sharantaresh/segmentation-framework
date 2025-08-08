import torch
from torchvision.models import resnet50

import torch.nn as nn
import torch.nn.functional as F

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ASPP, self).__init__()
        
        # Atrous rates for dilated convolutions
        rates = [1, 6, 12, 18]
        
        self.aspp1 = nn.Conv2d(in_channels, out_channels, 1, 1)
        self.aspp2 = nn.Conv2d(in_channels, out_channels, 3, 1, padding=rates[1], dilation=rates[1])
        self.aspp3 = nn.Conv2d(in_channels, out_channels, 3, 1, padding=rates[2], dilation=rates[2])
        self.aspp4 = nn.Conv2d(in_channels, out_channels, 3, 1, padding=rates[3], dilation=rates[3])
        
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, 1)
        )
        
        self.project = nn.Sequential(
            nn.Conv2d(5 * out_channels, out_channels, 1, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        
    def forward(self, x):
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=x4.shape[2:], mode='bilinear', align_corners=True)
        
        x = torch.cat((x1, x2, x3, x4, x5), dim=1)
        return self.project(x)

class DeepLabV3(nn.Module):
    def __init__(self, num_classes):
        super(DeepLabV3, self).__init__()
        
        # ResNet backbone
        backbone = resnet50(pretrained=True)
        self.backbone_features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4
        )
        
        self.aspp = ASPP(2048, 256)
        
        self.classifier = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, num_classes, 1)
        )
        
    def forward(self, x):
        input_shape = x.shape[-2:]
        
        # Extract features
        x = self.backbone_features(x)
        
        # Apply ASPP
        x = self.aspp(x)
        
        # Classification
        x = self.classifier(x)
        
        # Upsample to input resolution
        x = F.interpolate(x, size=input_shape, mode='bilinear', align_corners=True)
        
        return x

def create_deeplabv3(num_classes):
    """
    Factory function for creating a DeepLabV3 model
    Args:
        num_classes (int): Number of classes for segmentation
    Returns:
        DeepLabV3 model instance
    """
    return DeepLabV3(num_classes)