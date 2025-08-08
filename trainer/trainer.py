import torch
import os
from tqdm import tqdm
from utils.metrics import SegmentationMetrics

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, config, logger):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.logger = logger
        self.metrics = SegmentationMetrics()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        os.makedirs(config.training.checkpoint_dir, exist_ok=True)

    def train(self):
        best_val_loss = float('inf')
        start_epoch = 0
        
        if self.config.training.resume_from:
            start_epoch = self.load_checkpoint(self.config.training.resume_from)
        
        for epoch in range(start_epoch, self.config.training.epochs):
            train_loss = self.train_epoch(epoch)
            
            if epoch % self.config.training.val_interval == 0:
                val_loss = self.validate(epoch)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint(epoch, best=True)
            
            self.save_checkpoint(epoch)
            if self.scheduler:
                self.scheduler.step()

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        self.metrics.reset()
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            self.metrics.update(output.detach(), target)
            
            if batch_idx % self.config.logging.log_interval == 0:
                metrics = {
                    'train_loss': loss.item(),
                    **self.metrics.get_metrics()
                }
                self.logger.log_metrics(metrics, epoch * len(self.train_loader) + batch_idx)
        
        return total_loss / len(self.train_loader)

    def validate(self, epoch):
        self.model.eval()
        total_loss = 0
        self.metrics.reset()
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                total_loss += loss.item()
                self.metrics.update(output, target)
        
        val_loss = total_loss / len(self.val_loader)
        metrics = {
            'val_loss': val_loss,
            **self.metrics.get_metrics()
        }
        self.logger.log_metrics(metrics, epoch)
        
        return val_loss

    def save_checkpoint(self, epoch, best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
        }
        
        filename = f"checkpoint_epoch{epoch}.pth" if not best else "best_model.pth"
        path = os.path.join(self.config.training.checkpoint_dir, filename)
        torch.save(checkpoint, path)

    def load_checkpoint(self, path):
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        return checkpoint['epoch']