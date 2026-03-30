"""
Training loop for ailmo.

Features:
- bf16 mixed precision via torch.autocast
- Cosine learning rate schedule with linear warmup
- Gradient clipping
- Gradient accumulation for larger effective batch sizes
- Periodic evaluation and checkpointing
"""

import os
import math
import time
import torch
from torch.utils.data import DataLoader

from configs import ModelConfig, TrainConfig
from model import LLM
from data import TokenDataset, download_tiny_shakespeare, prepare_dataset


def get_lr(step: int, config: TrainConfig) -> float:
    """Cosine learning rate schedule with linear warmup."""
    # Linear warmup
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    # Cosine decay to min_lr
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return config.min_lr + (config.learning_rate - config.min_lr) * cosine


@torch.no_grad()
def evaluate(model: LLM, val_loader: DataLoader, device: torch.device, dtype: torch.dtype) -> float:
    """Run evaluation and return average loss."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    max_eval_batches = 20  # cap eval for speed

    for x, y in val_loader:
        if n_batches >= max_eval_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=dtype):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)
            )
        total_loss += loss.item()
        n_batches += 1

    model.train()
    return total_loss / max(n_batches, 1)


def train():
    # Configs
    model_config = ModelConfig()
    train_config = TrainConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if train_config.dtype == "bfloat16" else torch.float32
    print(f"Device: {device}, Precision: {train_config.dtype}")

    # --- Data ---
    if not os.path.exists(train_config.dataset_path):
        print("No training data found. Preparing TinyShakespeare...")
        text_path = download_tiny_shakespeare()
        prepare_dataset(text_path)

    train_ds = TokenDataset(train_config.dataset_path, model_config.context_length)
    val_ds = TokenDataset(train_config.val_dataset_path, model_config.context_length)

    # pin_memory=False since DGX Spark has unified memory (no CPU->GPU transfer)
    train_loader = DataLoader(
        train_ds, batch_size=train_config.batch_size, shuffle=True,
        num_workers=4, pin_memory=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_config.batch_size, shuffle=False,
        num_workers=2, pin_memory=False, drop_last=True,
    )

    # --- Model ---
    model = LLM(model_config).to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    # --- Optimizer ---
    # Separate weight decay: apply to 2D params (weight matrices), not to 1D (norms, biases)
    decay_params = [p for p in model.parameters() if p.dim() >= 2]
    no_decay_params = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": train_config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=train_config.learning_rate, betas=(train_config.beta1, train_config.beta2))

    # Try to compile for speed (may not work on all setups)
    compiled_model = model
    try:
        compiled_model = torch.compile(model)
        print("torch.compile: enabled")
    except Exception as e:
        print(f"torch.compile: disabled ({e})")

    # --- Training Loop ---
    os.makedirs(train_config.checkpoint_dir, exist_ok=True)
    train_iter = iter(train_loader)
    tokens_processed = 0
    t0 = time.time()

    print(f"\nStarting training for {train_config.max_steps} steps...")
    print(f"  Effective batch size: {train_config.batch_size * train_config.gradient_accumulation_steps}")
    print(f"  Tokens per step: {train_config.batch_size * train_config.gradient_accumulation_steps * model_config.context_length:,}")
    print()

    for step in range(train_config.max_steps):
        # Update learning rate
        lr = get_lr(step, train_config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Gradient accumulation
        optimizer.zero_grad()
        accum_loss = 0.0

        for micro_step in range(train_config.gradient_accumulation_steps):
            # Get next batch (restart iterator if exhausted)
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(device), y.to(device)
            tokens_processed += x.numel()

            with torch.autocast(device_type="cuda", dtype=dtype):
                logits = compiled_model(x)
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), y.view(-1)
                )
                # Scale loss for gradient accumulation
                loss = loss / train_config.gradient_accumulation_steps

            loss.backward()
            accum_loss += loss.item()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)

        optimizer.step()

        # --- Logging ---
        if step % train_config.log_interval == 0:
            elapsed = time.time() - t0
            tokens_per_sec = tokens_processed / elapsed if elapsed > 0 else 0
            print(
                f"step {step:5d} | loss {accum_loss:.4f} | lr {lr:.2e} | "
                f"{tokens_per_sec:,.0f} tok/s"
            )

        # --- Evaluation ---
        if step > 0 and step % train_config.eval_interval == 0:
            val_loss = evaluate(model, val_loader, device, dtype)
            print(f"  >>> eval loss: {val_loss:.4f}")

        # --- Checkpointing ---
        if step > 0 and step % train_config.save_interval == 0:
            ckpt_path = os.path.join(train_config.checkpoint_dir, f"step_{step}.pt")
            torch.save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "model_config": model_config,
                "train_config": train_config,
                "loss": accum_loss,
            }, ckpt_path)
            print(f"  >>> saved checkpoint: {ckpt_path}")

    # Final save
    final_path = os.path.join(train_config.checkpoint_dir, "final.pt")
    torch.save({
        "step": train_config.max_steps,
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
    }, final_path)
    print(f"\nTraining complete! Final checkpoint: {final_path}")

    total_time = time.time() - t0
    print(f"Total time: {total_time:.1f}s | Avg: {tokens_processed / total_time:,.0f} tok/s")


if __name__ == "__main__":
    train()
