import torch
import yaml
from types import SimpleNamespace
from models import UNet, FPN, DeepLabV3
from losses.losses import CombinedLoss
from trainer.trainer import Trainer
from utils.logger import Logger
from data.dataloader import get_dataloaders

def load_config(path):
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
    return SimpleNamespace(**config)

def get_model(config):
    models = {
        'unet': UNet,
        'fpn': FPN,
        'deeplabv3': DeepLabV3
    }
    return models[config.model.name](config)

def main():
    config = load_config("config/config.yaml")
    logger = Logger(config)
    
    train_loader, val_loader = get_dataloaders(config)
    
    model = get_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.training.epochs)
    criterion = CombinedLoss(config)
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        logger=logger
    )
    
    trainer.train()

if __name__ == "__main__":
    main()