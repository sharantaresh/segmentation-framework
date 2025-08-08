import torch

import torch.nn as nn
import torch.nn.functional as F

class FPN(nn.Module):
    def __init__(self, in_channels=3, num_classes=1):
        super(FPN, self).__init__()
        
        # Encoder (ResNet-like backbone)
        self.enc1 = self._make_layer(in_channels, 64, 3)  # C1
        self.enc2 = self._make_layer(64, 128, 3)         # C2
        self.enc3 = self._make_layer(128, 256, 3)        # C3
        self.enc4 = self._make_layer(256, 512, 3)        # C4
        
        # Lateral connections
        self.lateral4 = nn.Conv2d(512, 256, 1)
        self.lateral3 = nn.Conv2d(256, 256, 1)
        self.lateral2 = nn.Conv2d(128, 256, 1)
        self.lateral1 = nn.Conv2d(64, 256, 1)
        
        # FPN layers
        self.fpn4 = nn.Conv2d(256, 256, 3, padding=1)
        self.fpn3 = nn.Conv2d(256, 256, 3, padding=1)
        self.fpn2 = nn.Conv2d(256, 256, 3, padding=1)
        self.fpn1 = nn.Conv2d(256, 256, 3, padding=1)
        
        # Final layers
        self.final = nn.Conv2d(256, num_classes, 3, padding=1)
        
    def _make_layer(self, in_channels, out_channels, kernel_size):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        
    def _upsample_add(self, x, y):
        return F.interpolate(x, size=y.shape[2:], mode='bilinear', align_corners=True) + y
        
    def forward(self, x):
        # Encoder
        c1 = self.enc1(x)      # C1
        c2 = self.enc2(c1)     # C2
        c3 = self.enc3(c2)     # C3
        c4 = self.enc4(c3)     # C4
        
        # FPN
        p4 = self.lateral4(c4)
        p3 = self._upsample_add(p4, self.lateral3(c3))
        p2 = self._upsample_add(p3, self.lateral2(c2))
        p1 = self._upsample_add(p2, self.lateral1(c1))
        
        # Final convolutions
        p4 = self.fpn4(p4)
        p3 = self.fpn3(p3)
        p2 = self.fpn2(p2)
        p1 = self.fpn1(p1)
        
        # Upsample all to the same size as p1
        p4 = F.interpolate(p4, size=p1.shape[2:], mode='bilinear', align_corners=True)
        p3 = F.interpolate(p3, size=p1.shape[2:], mode='bilinear', align_corners=True)
        p2 = F.interpolate(p2, size=p1.shape[2:], mode='bilinear', align_corners=True)
        
        # Combine all feature maps
        out = (p1 + p2 + p3 + p4) / 4
        out = self.final(out)
        
        return F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=True)
