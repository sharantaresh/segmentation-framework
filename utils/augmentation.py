import albumentations as A
from albumentations.pytorch import ToTensorV2

class AugmentationPipeline:
    def __init__(self, config):
        self.transforms = []
        if config.augmentation.enabled:
            for transform in config.augmentation.transforms:
                if transform == "RandomRotation":
                    self.transforms.append(A.Rotate(limit=30, p=config.augmentation.probability))
                elif transform == "RandomFlip":
                    self.transforms.append(A.HorizontalFlip(p=config.augmentation.probability))
                elif transform == "RandomBrightness":
                    self.transforms.append(A.RandomBrightnessContrast(p=config.augmentation.probability))
                elif transform == "RandomContrast":
                    self.transforms.append(A.RandomContrast(p=config.augmentation.probability))
        
        self.transforms.append(ToTensorV2())
        self.aug = A.Compose(self.transforms)

    def __call__(self, image, mask=None):
        if mask is None:
            return self.aug(image=image)["image"]
        return self.aug(image=image, mask=mask)