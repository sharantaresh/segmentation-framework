from torch.utils.data import DataLoader
from .dataset import SegmentationDataset

def get_dataloaders(config):
    train_dataset = SegmentationDataset(
        image_dir=config.data.train_image_dir,
        mask_dir=config.data.train_mask_dir,
        config=config,
        split='train'
    )
    
    val_dataset = SegmentationDataset(
        image_dir=config.data.val_image_dir,
        mask_dir=config.data.val_mask_dir,
        config=config,
        split='val'
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader