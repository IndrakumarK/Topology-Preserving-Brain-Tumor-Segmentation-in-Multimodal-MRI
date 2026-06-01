import os
import torch
import argparse
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

from models.ntmn import NTMN

from training.optimizer import get_optimizer
from training.scheduler import get_scheduler

from training.checkpoint import (
    save_checkpoint
)

from training.seed_initialization import (
    initialize_seed
)

from training.early_stopping import (
    EarlyStopping
)

from evaluation.metrics import (
    evaluate_metrics
)

from losses.dice_loss import dice_loss

from losses.morphology_loss import (
    morphology_loss
)

from losses.topology_loss import (
    topology_loss
)

from losses.connectivity_loss import (
    connectivity_loss
)

from losses.smoothness_loss import (
    smoothness_loss
)

from losses.uncertainty_loss import (
    uncertainty_loss
)

from losses.total_loss import (
    total_ntmn_loss
)

from utils.gpu_utils import get_device
from utils.logger import get_logger

# ==========================================================
# ARGUMENT PARSER
# ==========================================================
parser = argparse.ArgumentParser(

    description="NTMN Training Pipeline"

)

parser.add_argument(

    "--epochs",
    type=int,
    default=150

)

parser.add_argument(

    "--batch_size",
    type=int,
    default=8

)

parser.add_argument(

    "--learning_rate",
    type=float,
    default=1e-4

)

parser.add_argument(

    "--checkpoint_dir",
    type=str,
    default="checkpoints"

)

parser.add_argument(

    "--save_frequency",
    type=int,
    default=10

)

args = parser.parse_args()

# ==========================================================
# CREATE CHECKPOINT DIRECTORY
# ==========================================================
os.makedirs(

    args.checkpoint_dir,
    exist_ok=True

)

# ==========================================================
# LOGGER
# ==========================================================
logger = get_logger(

    os.path.join(
        args.checkpoint_dir,
        "training.log"
    )

)

# ==========================================================
# DEVICE
# ==========================================================
device = get_device()

print(f"\nUsing Device: {device}")

# ==========================================================
# RANDOM SEEDS
# ==========================================================
SEEDS = [42, 123, 999]

# ==========================================================
# PLACEHOLDER DATASET
# ==========================================================
# Replace with actual BraTS dataloader

class DummyDataset(torch.utils.data.Dataset):

    def __len__(self):

        return 50

    def __getitem__(self, idx):

        image = torch.randn(
            4,
            224,
            224
        )

        mask = torch.randint(
            0,
            4,
            (224, 224)
        )

        return image, mask

train_dataset = DummyDataset()

val_dataset = DummyDataset()

train_loader = DataLoader(

    train_dataset,

    batch_size=args.batch_size,

    shuffle=True

)

val_loader = DataLoader(

    val_dataset,

    batch_size=args.batch_size,

    shuffle=False

)

# ==========================================================
# TRAINING ACROSS MULTIPLE SEEDS
# ==========================================================
for seed in SEEDS:

    print(f"\nTraining with Seed: {seed}")

    logger.info(f"Training Seed: {seed}")

    initialize_seed(seed)

    # ======================================================
    # MODEL
    # ======================================================
    model = NTMN()

    model = model.to(device)

    # ======================================================
    # OPTIMIZER
    # ======================================================
    optimizer = get_optimizer(

        model,

        learning_rate=args.learning_rate

    )

    # ======================================================
    # SCHEDULER
    # ======================================================
    scheduler = get_scheduler(

        optimizer,

        total_epochs=args.epochs

    )

    # ======================================================
    # EARLY STOPPING
    # ======================================================
    early_stopping = EarlyStopping(
        patience=20
    )

    best_validation_loss = np.inf

    # ======================================================
    # TRAINING LOOP
    # ======================================================
    for epoch in range(args.epochs):

        model.train()

        running_loss = 0.0

        progress_bar = tqdm(

            train_loader,

            desc=f"Epoch {epoch+1}/{args.epochs}"

        )

        for images, masks in progress_bar:

            images = images.to(device)

            masks = masks.to(device)

            # ==============================================
            # FORWARD
            # ==============================================
            predictions = model(images)

            probabilities = torch.softmax(
                predictions,
                dim=1
            )

            predicted_masks = torch.argmax(
                probabilities,
                dim=1
            )

            # ==============================================
            # DICE LOSS
            # ==============================================
            dice_component = dice_loss(

                probabilities,

                torch.nn.functional.one_hot(
                    masks,
                    num_classes=4
                ).permute(0, 3, 1, 2).float()

            )

            # ==============================================
            # MORPHOLOGY LOSS
            # ==============================================
            morphology_component = morphology_loss(

                probabilities,

                probabilities.detach()

            )

            # ==============================================
            # TOPOLOGY LOSS
            # ==============================================
            topology_component = topology_loss(

                probabilities,

                probabilities.detach()

            )

            # ==============================================
            # CONNECTIVITY LOSS
            # ==============================================
            connectivity_component = connectivity_loss(

                probabilities,

                probabilities.detach()

            )

            # ==============================================
            # SMOOTHNESS LOSS
            # ==============================================
            smoothness_component = smoothness_loss(
                probabilities
            )

            # ==============================================
            # UNCERTAINTY MAP
            # ==============================================
            uncertainty_map = -torch.sum(

                probabilities *

                torch.log(
                    probabilities + 1e-8
                ),

                dim=1,
                keepdim=True

            )

            # ==============================================
            # UNCERTAINTY LOSS
            # ==============================================
            uncertainty_component = uncertainty_loss(

                uncertainty_map,

                dice_component,

                topology_component

            )

            # ==============================================
            # TOTAL LOSS
            # ==============================================
            loss = total_ntmn_loss(

                dice_component,

                morphology_component,

                topology_component,

                connectivity_component,

                smoothness_component,

                uncertainty_component

            )

            # ==============================================
            # BACKPROPAGATION
            # ==============================================
            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            progress_bar.set_postfix({

                "Loss": f"{loss.item():.4f}"

            })

        # ==================================================
        # AVERAGE TRAIN LOSS
        # ==================================================
        train_loss = (

            running_loss / len(train_loader)

        )

        # ==================================================
        # VALIDATION
        # ==================================================
        model.eval()

        validation_loss = 0.0

        dice_scores = []

        with torch.no_grad():

            for images, masks in val_loader:

                images = images.to(device)

                masks = masks.to(device)

                predictions = model(images)

                probabilities = torch.softmax(

                    predictions,
                    dim=1

                )

                predicted_masks = torch.argmax(

                    probabilities,
                    dim=1

                )

                val_loss = dice_loss(

                    probabilities,

                    torch.nn.functional.one_hot(
                        masks,
                        num_classes=4
                    ).permute(0, 3, 1, 2).float()

                )

                validation_loss += val_loss.item()

                metrics = evaluate_metrics(

                    predicted_masks.cpu().numpy(),

                    masks.cpu().numpy()

                )

                dice_scores.append(
                    metrics["DSC"]
                )

        validation_loss /= len(val_loader)

        mean_dice = np.mean(dice_scores)

        # ==================================================
        # SCHEDULER STEP
        # ==================================================
        scheduler.step()

        # ==================================================
        # LOGGING
        # ==================================================
        logger.info(

            f"Epoch {epoch+1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {validation_loss:.4f} | "
            f"DSC: {mean_dice:.4f}"

        )

        print(

            f"\nEpoch {epoch+1}/{args.epochs}"

        )

        print(

            f"Train Loss: {train_loss:.4f}"

        )

        print(

            f"Validation Loss: {validation_loss:.4f}"

        )

        print(

            f"Mean DSC: {mean_dice:.4f}"

        )

        # ==================================================
        # SAVE BEST MODEL
        # ==================================================
        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            best_model_path = os.path.join(

                args.checkpoint_dir,

                f"ntmn_best_seed_{seed}.pth"

            )

            save_checkpoint(

                model,

                optimizer,

                epoch,

                best_model_path

            )

            print(

                "\nBest Model Saved."

            )

        # ==================================================
        # PERIODIC CHECKPOINT
        # ==================================================
        if (epoch + 1) % args.save_frequency == 0:

            checkpoint_path = os.path.join(

                args.checkpoint_dir,

                f"ntmn_epoch_{epoch+1}_seed_{seed}.pth"

            )

            save_checkpoint(

                model,

                optimizer,

                epoch,

                checkpoint_path

            )

        # ==================================================
        # EARLY STOPPING
        # ==================================================
        stop_training = early_stopping.step(
            validation_loss
        )

        if stop_training:

            print(

                "\nEarly stopping triggered."

            )

            break

# ==========================================================
# TRAINING COMPLETED
# ==========================================================
print("\nNTMN Training Completed Successfully.")