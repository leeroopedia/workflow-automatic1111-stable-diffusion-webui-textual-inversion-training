"""
Textual inversion training loop.

Implements the core training loop for optimizing embedding vectors.
Handles gradient accumulation, mixed-precision training, periodic
checkpointing, and preview image generation.

Reference: AUTOMATIC1111/stable-diffusion-webui modules/textual_inversion/textual_inversion.py
    (train_embedding function, lines 400-688)
"""

import csv
import logging
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.models.embedding import Embedding
from src.training.learn_schedule import LearnRateScheduler

logger = logging.getLogger(__name__)


class TextualInversionTrainer:
    """Trainer for textual inversion embeddings.

    Manages the training loop, optimizer, gradient accumulation,
    checkpointing, and logging. Only the embedding vectors are optimized;
    all other model parameters remain frozen.

    Args:
        embedding: The Embedding to train.
        learn_rate: Piecewise learning rate schedule string.
        steps: Total number of training steps.
        batch_size: Training batch size.
        gradient_step: Number of gradient accumulation steps before
            each optimizer update.
        clip_grad_mode: Gradient clipping mode: 'disabled', 'value', or 'norm'.
        clip_grad_value: Gradient clipping threshold.
        save_embedding_every: Save a checkpoint every N steps (0 to disable).
        log_directory: Directory for saving logs and checkpoints.
        device: Training device ('cuda', 'cpu', etc.).
    """

    def __init__(
        self,
        embedding: Embedding,
        learn_rate: str = "0.005:100, 0.001:1000, 0.0001",
        steps: int = 5000,
        batch_size: int = 1,
        gradient_step: int = 1,
        clip_grad_mode: str = "disabled",
        clip_grad_value: float = 1.0,
        save_embedding_every: int = 500,
        log_directory: str = "./logs",
        device: str = "cuda",
    ) -> None:
        self.embedding = embedding
        self.learn_rate = learn_rate
        self.steps = steps
        self.batch_size = batch_size
        self.gradient_step = gradient_step
        self.clip_grad_mode = clip_grad_mode
        self.clip_grad_value = clip_grad_value
        self.save_embedding_every = save_embedding_every
        self.log_directory = log_directory
        self.device = device

        # Setup directories
        self.checkpoint_dir = os.path.join(log_directory, "checkpoints")
        self.log_file = os.path.join(log_directory, "loss.csv")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # Training state
        self.optimizer: Optional[torch.optim.AdamW] = None
        self.scheduler: Optional[LearnRateScheduler] = None
        self.scaler: Optional[torch.amp.GradScaler] = None
        self.loss_history: List[float] = []
        self.current_step: int = 0

    def _setup_optimizer(self) -> None:
        """Initialize the optimizer and learning rate scheduler."""
        self.embedding.vec = self.embedding.vec.to(self.device)
        self.embedding.vec.requires_grad_(True)

        self.optimizer = torch.optim.AdamW(
            [self.embedding.vec],
            lr=0.0,  # LR managed by scheduler
            weight_decay=0.0,
        )

        # Restore optimizer state if available
        if self.embedding.optimizer_state_dict is not None:
            try:
                self.optimizer.load_state_dict(self.embedding.optimizer_state_dict)
                logger.info("Restored optimizer state from embedding checkpoint")
            except Exception as e:
                logger.warning("Failed to restore optimizer state: %s", e)

        self.scheduler = LearnRateScheduler(
            self.learn_rate,
            self.steps,
            cur_step=self.embedding.step or 0,
        )

        # Mixed precision for CUDA
        if self.device == "cuda" and torch.cuda.is_available():
            self.scaler = torch.amp.GradScaler("cuda")
        else:
            self.scaler = None

    def _clip_gradients(self) -> None:
        """Apply gradient clipping to the embedding vectors."""
        if self.clip_grad_mode == "value":
            torch.nn.utils.clip_grad_value_([self.embedding.vec], self.clip_grad_value)
        elif self.clip_grad_mode == "norm":
            torch.nn.utils.clip_grad_norm_([self.embedding.vec], self.clip_grad_value)

    def _save_checkpoint(self, step: int) -> str:
        """Save an embedding checkpoint.

        Args:
            step: Current training step.

        Returns:
            Path to the saved checkpoint file.
        """
        filename = os.path.join(
            self.checkpoint_dir,
            f"{self.embedding.name}-{step}.pt",
        )

        # Save optimizer state with embedding
        self.embedding.optimizer_state_dict = self.optimizer.state_dict()
        self.embedding.step = step
        self.embedding.save(filename)

        logger.info("Saved checkpoint at step %d: %s", step, filename)
        return filename

    def _log_loss(self, step: int, loss: float) -> None:
        """Append loss to the CSV log file."""
        file_exists = os.path.exists(self.log_file)
        with open(self.log_file, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["step", "loss", "learn_rate"])
            writer.writerow([step, f"{loss:.6f}", f"{self.scheduler.learn_rate:.8f}"])

    def train(
        self,
        compute_loss_fn: Callable[[torch.Tensor, List[str], Optional[torch.Tensor]], torch.Tensor],
        dataloader: "torch.utils.data.DataLoader",
        callback_fn: Optional[Callable[[int, float, "Embedding"], None]] = None,
    ) -> Embedding:
        """Execute the training loop.

        The training loop follows the AUTOMATIC1111 WebUI pattern:
        1. Sample a batch of pre-encoded latents and prompt texts
        2. Compute loss using the provided loss function
        3. Accumulate gradients over gradient_step iterations
        4. Clip gradients and update optimizer
        5. Periodically save checkpoints and log metrics

        Args:
            compute_loss_fn: Function that computes the training loss.
                Signature: (latent_batch, cond_texts, weights) -> scalar loss.
                This function should:
                - Encode the prompt texts through CLIP (with the embedding injected)
                - Run a forward pass through the UNet
                - Compute MSE between predicted and actual noise
            dataloader: DataLoader yielding batches with keys:
                'latent_sample', 'cond_text', 'weight'.
            callback_fn: Optional callback invoked after each optimizer step.
                Receives (step, loss, embedding).

        Returns:
            The trained Embedding with updated vectors.
        """
        self._setup_optimizer()

        initial_step = self.embedding.step or 0
        self.current_step = initial_step

        logger.info(
            "Starting textual inversion training: "
            "embedding='%s', steps=%d-%d, batch_size=%d, "
            "gradient_accumulation=%d, device=%s",
            self.embedding.name,
            initial_step,
            self.steps,
            self.batch_size,
            self.gradient_step,
            self.device,
        )

        pbar = tqdm(
            total=self.steps - initial_step,
            desc=f"Training '{self.embedding.name}'",
            initial=0,
        )

        accumulated_loss = 0.0
        accumulation_count = 0
        data_iter = iter(dataloader)

        try:
            for step in range(initial_step, self.steps):
                if self.scheduler.finished:
                    logger.info(
                        "Learning rate schedule exhausted at step %d", step
                    )
                    break

                # Apply learning rate schedule
                self.scheduler.apply(self.optimizer, step)

                # Get next batch (restart iterator if exhausted)
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(dataloader)
                    batch = next(data_iter)

                latent_sample = batch["latent_sample"].to(self.device)
                cond_text = batch["cond_text"]
                weight = batch.get("weight")
                if weight is not None:
                    weight = weight.to(self.device)

                # Forward pass with optional mixed precision
                if self.scaler is not None:
                    with torch.amp.autocast("cuda"):
                        loss = compute_loss_fn(latent_sample, cond_text, weight)
                        loss = loss / self.gradient_step
                    self.scaler.scale(loss).backward()
                else:
                    loss = compute_loss_fn(latent_sample, cond_text, weight)
                    loss = loss / self.gradient_step
                    loss.backward()

                accumulated_loss += loss.item()
                accumulation_count += 1

                # Optimizer step after gradient accumulation
                if accumulation_count >= self.gradient_step:
                    self._clip_gradients()

                    if self.scaler is not None:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()

                    self.optimizer.zero_grad(set_to_none=True)

                    avg_loss = accumulated_loss
                    self.loss_history.append(avg_loss)
                    self._log_loss(step, avg_loss)

                    accumulated_loss = 0.0
                    accumulation_count = 0

                    self.embedding.step = step + 1
                    self.current_step = step + 1

                    pbar.set_postfix(
                        loss=f"{avg_loss:.4f}",
                        lr=f"{self.scheduler.learn_rate:.6f}",
                    )
                    pbar.update(1)

                    # Invoke callback
                    if callback_fn is not None:
                        callback_fn(step + 1, avg_loss, self.embedding)

                    # Save checkpoint
                    if (
                        self.save_embedding_every > 0
                        and (step + 1) % self.save_embedding_every == 0
                    ):
                        self._save_checkpoint(step + 1)

        except KeyboardInterrupt:
            logger.info("Training interrupted by user at step %d", self.current_step)
        finally:
            pbar.close()

        # Save final embedding
        final_path = self._save_checkpoint(self.current_step)
        logger.info(
            "Training complete. Final embedding saved to %s "
            "(step %d, final loss %.4f)",
            final_path,
            self.current_step,
            self.loss_history[-1] if self.loss_history else float("nan"),
        )

        return self.embedding
