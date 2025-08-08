import wandb
import logging
import os

class Logger:
    def __init__(self, config):
        self.config = config
        if config.logging.wandb:
            wandb.init(project=config.logging.project_name)
            wandb.config.update(config)

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging

    def log_metrics(self, metrics, step):
        if self.config.logging.wandb:
            wandb.log(metrics, step=step)
        
        if step % self.config.logging.log_interval == 0:
            metric_str = " ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
            self.logger.info(f"Step {step}: {metric_str}")