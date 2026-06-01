import torch

from train_epoch import train_one_epoch
from validate import validate_model


class Trainer:

    def __init__(

        self,
        model,
        optimizer,
        scheduler,
        train_loader,
        val_loader,
        device

    ):

        self.model = model

        self.optimizer = optimizer

        self.scheduler = scheduler

        self.train_loader = train_loader

        self.val_loader = val_loader

        self.device = device

    def train(

        self,
        epochs

    ):

        for epoch in range(epochs):

            train_loss = train_one_epoch(

                self.model,
                self.train_loader,
                self.optimizer,
                self.device
            )

            validation_metrics = validate_model(

                self.model,
                self.val_loader,
                self.device
            )

            self.scheduler.step()

            print(

                f"Epoch {epoch+1} | "
                f"Train Loss: {train_loss:.4f}"

            )