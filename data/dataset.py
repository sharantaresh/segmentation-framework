import os
import cv2
import numpy as np
from torch.utils.data import Dataset
from utils.augmentation import AugmentationPipeline

class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, config, transform=None, split='train'):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.split = split
        self.config = config
        
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        self.masks = sorted([f for f in os.listdir(mask_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        assert len(self.images) == len(self.masks), "Number of images and masks must match!"
        
        if transform is None and split == 'train' and config.augmentation.enabled:
            self.transform = AugmentationPipeline(config)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        image = image.astype(np.float32) / 255.0
        mask = (mask > 0).astype(np.float32)
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        return image, mask