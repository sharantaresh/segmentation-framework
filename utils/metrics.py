import torch
import numpy as np
from sklearn.metrics import confusion_matrix

class SegmentationMetrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.dice_scores = []
        self.iou_scores = []
        self.pixel_accuracies = []

    def update(self, pred, target):
        pred = torch.sigmoid(pred) > 0.5
        pred = pred.cpu().numpy()
        target = target.cpu().numpy()

        # Dice score
        intersection = np.sum(pred * target)
        dice = (2. * intersection) / (np.sum(pred) + np.sum(target) + 1e-6)
        self.dice_scores.append(dice)

        # IoU
        intersection = np.sum(pred * target)
        union = np.sum(pred) + np.sum(target) - intersection
        iou = intersection / (union + 1e-6)
        self.iou_scores.append(iou)

        # Pixel accuracy
        accuracy = np.mean(pred == target)
        self.pixel_accuracies.append(accuracy)

    def get_metrics(self):
        return {
            'dice': np.mean(self.dice_scores),
            'iou': np.mean(self.iou_scores),
            'pixel_acc': np.mean(self.pixel_accuracies)
        }