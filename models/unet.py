import torch
import torch.nn as nn
from .backbones import get_backbone

class UNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.backbone = get_backbone(config.model.backbone)
        
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(512, 256),
            DecoderBlock(256, 128),
            DecoderBlock(128, 64),
            DecoderBlock(64, 32)
        ])
        
        self.final_conv = nn.Conv2d(32, config.model.num_classes, kernel_size=1)
    
    def forward(self, x):
        features = self.backbone(x)
        
        x = features[-1]
        for i, decoder in enumerate(self.decoder_blocks):
            x = decoder(x, features[-2-i] if i < len(features)-1 else None)
        
        return self.final_conv(x)

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels*2, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, skip=None):
        x = self.upconv(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)