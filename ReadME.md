# Image Segmentation Framework

A comprehensive framework for image segmentation tasks with multiple architectures and backbones.

## Features
- Multiple model architectures (UNet, FPN, DeepLabV3)
- Various backbones (SonoNet, ResNet, EfficientNet)
- Multiple loss functions (Dice, Cross Entropy, Focal)
- Data augmentation
- Metrics tracking
- Checkpointing
- Wandb logging

## Installation
```bash
pip install -r requirements.txt
```

## Usage
1. Update configuration in `config/config.yaml`
2. Prepare your dataset
3. Run training:
```bash
python train.py
```

## Project Structure
```
segmentation/
├── config/
│   └── config.yaml
├── data/
│   ├── dataset.py
│   └── dataloader.py
├── models/
│   ├── unet.py
│   ├── fpn.py
│   ├── deeplabv3.py
│   └── backbones.py
├── losses/
│   └── losses.py
├── utils/
│   ├── metrics.py
│   ├── logger.py
│   └── augmentation.py
└── trainer/
    └── trainer.py
```