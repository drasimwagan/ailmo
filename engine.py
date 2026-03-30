"""
Training engine with pause/resume/stop control.

The engine runs training in a background thread with a step-based control loop.
It trains for a configurable number of steps (a "chunk"), then pauses and waits
for the user to continue, or it can be set to run continuously.

States: idle -> running <-> paused -> stopped -> idle
"""

import os
import math
import time
import threading
import torch
from torch.utils.data import DataLoader
from dataclasses import dataclass, field

from configs import ModelConfig, TrainConfig
from model import LLM
from data import TokenDataset, download_tiny_shakespeare, prepare_dataset, get_tokenizer
from generate import generate


@dataclass
class TrainingMetrics:
    """Stores all training metrics for the dashboard."""
    losses: list = field(default_factory=list)       # (step, loss)
    val_losses: list = field(default_factory=list)    # (step, val_loss)
    learning_rates: list = field(default_factory=list)  # (step, lr)
    tokens_per_sec: list = field(default_factory=list)  # (step, tok/s)


class TrainingEngine:
    """Controllable training engine that runs in a background thread."""

    # States
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"

    def __init__(self):
        self.state = self.IDLE
        self.model: LLM | None = None
        self.optimizer = None
        self.model_config = ModelConfig()
        self.train_config = TrainConfig()

        self.current_step = 0
        self.steps_per_chunk = 50  # configurable: how many steps before auto-pause
        self.auto_pause = True     # if True, pause after each chunk
        self.metrics = TrainingMetrics()

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # start unpaused

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16

        self.train_loader = None
        self.val_loader = None
        self._train_iter = None
        self._log_messages: list[str] = []

    def log(self, msg: str):
        timestamp = time.strftime("%H:%M:%S")
        line = f"[{timestamp}] {msg}"
        self._log_messages.append(line)
        # Keep last 500 messages
        if len(self._log_messages) > 500:
            self._log_messages = self._log_messages[-500:]
        print(line)

    def get_logs(self, since: int = 0) -> list[str]:
        return self._log_messages[since:]

    def get_status(self) -> dict:
        return {
            "state": self.state,
            "current_step": self.current_step,
            "max_steps": self.train_config.max_steps,
            "steps_per_chunk": self.steps_per_chunk,
            "auto_pause": self.auto_pause,
            "metrics": {
                "losses": self.metrics.losses[-200:],
                "val_losses": self.metrics.val_losses,
                "learning_rates": self.metrics.learning_rates[-200:],
                "tokens_per_sec": self.metrics.tokens_per_sec[-200:],
            },
            "log_count": len(self._log_messages),
            "model_params": self.model.count_parameters() if self.model else 0,
        }

    def configure(self, steps_per_chunk: int = 50, auto_pause: bool = True,
                  max_steps: int = 5000, learning_rate: float = 3e-4,
                  batch_size: int = 32, gradient_accumulation_steps: int = 4):
        """Configure training before starting."""
        if self.state == self.RUNNING:
            return False, "Cannot configure while running"

        self.steps_per_chunk = steps_per_chunk
        self.auto_pause = auto_pause
        self.train_config.max_steps = max_steps
        self.train_config.learning_rate = learning_rate
        self.train_config.batch_size = batch_size
        self.train_config.gradient_accumulation_steps = gradient_accumulation_steps
        self.log(f"Configured: chunk={steps_per_chunk}, auto_pause={auto_pause}, "
                 f"max_steps={max_steps}, lr={learning_rate}, bs={batch_size}, "
                 f"grad_accum={gradient_accumulation_steps}")
        return True, "Configured"

    def _ensure_data_loaders(self):
        """Lazily initialize train/val DataLoaders without touching model or optimizer.

        This is safe to call multiple times — it only creates loaders if they're None.
        Separated from model init so checkpoint loading can reinitialize loaders
        without recreating the model.
        """
        if self.train_loader is not None and self.val_loader is not None:
            return

        if not os.path.exists(self.train_config.dataset_path):
            self.log("Preparing TinyShakespeare dataset...")
            text_path = download_tiny_shakespeare()
            prepare_dataset(text_path)

        train_ds = TokenDataset(self.train_config.dataset_path, self.model_config.context_length)
        val_ds = TokenDataset(self.train_config.val_dataset_path, self.model_config.context_length)

        self.train_loader = DataLoader(
            train_ds, batch_size=self.train_config.batch_size, shuffle=True,
            num_workers=4, pin_memory=False, drop_last=True,
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=self.train_config.batch_size, shuffle=False,
            num_workers=2, pin_memory=False, drop_last=True,
        )
        self.log("Data loaders initialized")

    def _init_model_and_data(self):
        """Initialize model, optimizer, and data loaders."""
        self._ensure_data_loaders()

        # Model
        self.model = LLM(self.model_config).to(self.device)
        self.log(f"Model initialized: {self.model.count_parameters():,} parameters")

        # Optimizer
        decay_params = [p for p in self.model.parameters() if p.dim() >= 2]
        no_decay_params = [p for p in self.model.parameters() if p.dim() < 2]
        self.optimizer = torch.optim.AdamW([
            {"params": decay_params, "weight_decay": self.train_config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ], lr=self.train_config.learning_rate,
           betas=(self.train_config.beta1, self.train_config.beta2))

    def _get_lr(self, step: int) -> float:
        cfg = self.train_config
        if step < cfg.warmup_steps:
            return cfg.learning_rate * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return cfg.min_lr + (cfg.learning_rate - cfg.min_lr) * cosine

    def start(self):
        """Start or resume training."""
        if self.state == self.RUNNING:
            return False, "Already running"

        if self.state == self.PAUSED:
            # Resume
            self._pause_event.set()
            self.state = self.RUNNING
            self.log("Resumed training")
            return True, "Resumed"

        # Fresh start
        self._stop_event.clear()
        self._pause_event.set()
        self.state = self.RUNNING

        self._thread = threading.Thread(target=self._train_loop, daemon=True)
        self._thread.start()
        return True, "Started"

    def pause(self):
        """Pause training after the current step completes."""
        if self.state != self.RUNNING:
            return False, "Not running"
        self._pause_event.clear()
        self.state = self.PAUSED
        self.log("Pausing after current step...")
        return True, "Pausing"

    def stop(self):
        """Stop training and save checkpoint."""
        if self.state not in (self.RUNNING, self.PAUSED):
            return False, "Not running"

        self.state = self.STOPPING
        self._stop_event.set()
        self._pause_event.set()  # unblock if paused

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=30)

        self.state = self.IDLE
        self.log("Training stopped")
        return True, "Stopped"

    def _save_checkpoint(self, tag: str = None):
        if self.model is None:
            return
        os.makedirs(self.train_config.checkpoint_dir, exist_ok=True)
        name = tag or f"step_{self.current_step}"
        path = os.path.join(self.train_config.checkpoint_dir, f"{name}.pt")
        torch.save({
            "step": self.current_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "model_config": self.model_config,
            "train_config": self.train_config,
            "metrics": {
                "losses": self.metrics.losses,
                "val_losses": self.metrics.val_losses,
            },
        }, path)
        self.log(f"Checkpoint saved: {path}")
        return path

    def load_checkpoint(self, path: str = None):
        """Load a checkpoint to resume training."""
        if self.state == self.RUNNING:
            return False, "Cannot load while running"

        if path is None:
            # Find latest checkpoint
            ckpt_dir = self.train_config.checkpoint_dir
            if not os.path.exists(ckpt_dir):
                return False, "No checkpoints found"
            files = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
            if not files:
                return False, "No checkpoints found"
            # Sort by step number
            files.sort(key=lambda f: int(f.replace("step_", "").replace(".pt", ""))
                       if f.startswith("step_") else 0)
            path = os.path.join(ckpt_dir, files[-1])

        self.log(f"Loading checkpoint: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model_config = ckpt["model_config"]
        self.current_step = ckpt["step"]

        if self.model is None:
            self._init_model_and_data()
        else:
            # Model exists but data loaders may be stale/None after a stop
            self._ensure_data_loaders()

        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt and self.optimizer:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "metrics" in ckpt:
            self.metrics.losses = ckpt["metrics"].get("losses", [])
            self.metrics.val_losses = ckpt["metrics"].get("val_losses", [])

        self.log(f"Loaded checkpoint at step {self.current_step}")
        return True, f"Loaded step {self.current_step}"

    def _train_loop(self):
        """Main training loop — runs in a background thread."""
        try:
            if self.model is None:
                self._init_model_and_data()
            else:
                self._ensure_data_loaders()

            self._train_iter = iter(self.train_loader)
            cfg = self.train_config
            chunk_start = self.current_step
            t0 = time.time()
            tokens_in_window = 0

            self.log(f"Training from step {self.current_step} to {cfg.max_steps}")
            self.log(f"Effective batch: {cfg.batch_size * cfg.gradient_accumulation_steps} | "
                     f"Chunk size: {self.steps_per_chunk} steps | "
                     f"Auto-pause: {self.auto_pause}")

            while self.current_step < cfg.max_steps:
                # Check stop
                if self._stop_event.is_set():
                    self._save_checkpoint()
                    break

                # Check pause
                if not self._pause_event.is_set():
                    self._save_checkpoint()
                    self.log(f"Paused at step {self.current_step}")
                    self._pause_event.wait()  # block until resumed
                    if self._stop_event.is_set():
                        break
                    self.log(f"Resumed at step {self.current_step}")
                    t0 = time.time()
                    tokens_in_window = 0

                # Auto-pause after chunk
                if (self.auto_pause and self.current_step > chunk_start
                        and (self.current_step - chunk_start) % self.steps_per_chunk == 0):
                    self._save_checkpoint()
                    self.log(f"Chunk complete ({self.steps_per_chunk} steps). Paused at step {self.current_step}.")
                    self.state = self.PAUSED
                    self._pause_event.clear()
                    self._pause_event.wait()
                    if self._stop_event.is_set():
                        break
                    self.state = self.RUNNING
                    t0 = time.time()
                    tokens_in_window = 0

                # --- One training step ---
                lr = self._get_lr(self.current_step)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr

                self.optimizer.zero_grad()
                accum_loss = 0.0

                for _ in range(cfg.gradient_accumulation_steps):
                    try:
                        x, y = next(self._train_iter)
                    except StopIteration:
                        self._train_iter = iter(self.train_loader)
                        x, y = next(self._train_iter)

                    x, y = x.to(self.device), y.to(self.device)
                    tokens_in_window += x.numel()

                    with torch.autocast(device_type="cuda", dtype=self.dtype):
                        logits = self.model(x)
                        loss = torch.nn.functional.cross_entropy(
                            logits.view(-1, logits.size(-1)), y.view(-1)
                        )
                        loss = loss / cfg.gradient_accumulation_steps

                    loss.backward()
                    accum_loss += loss.item()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.optimizer.step()

                # Record metrics
                elapsed = time.time() - t0
                tok_s = tokens_in_window / elapsed if elapsed > 0 else 0
                self.metrics.losses.append((self.current_step, round(accum_loss, 4)))
                self.metrics.learning_rates.append((self.current_step, lr))
                self.metrics.tokens_per_sec.append((self.current_step, round(tok_s)))

                # Log periodically
                if self.current_step % cfg.log_interval == 0:
                    self.log(f"step {self.current_step:5d} | loss {accum_loss:.4f} | "
                             f"lr {lr:.2e} | {tok_s:,.0f} tok/s")

                # Eval periodically
                if self.current_step > 0 and self.current_step % cfg.eval_interval == 0:
                    val_loss = self._evaluate()
                    self.metrics.val_losses.append((self.current_step, round(val_loss, 4)))
                    self.log(f"  >>> eval loss: {val_loss:.4f}")

                # Save periodically
                if self.current_step > 0 and self.current_step % cfg.save_interval == 0:
                    self._save_checkpoint()

                self.current_step += 1

            # Done
            if not self._stop_event.is_set():
                self._save_checkpoint("final")
                self.log("Training complete!")

        except Exception as e:
            self.log(f"ERROR: {e}")
            import traceback
            self.log(traceback.format_exc())
        finally:
            self.state = self.IDLE if self._stop_event.is_set() else self.state
            if self.current_step >= self.train_config.max_steps:
                self.state = self.IDLE

    @torch.no_grad()
    def _evaluate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        n = 0
        for x, y in self.val_loader:
            if n >= 20:
                break
            x, y = x.to(self.device), y.to(self.device)
            with torch.autocast(device_type="cuda", dtype=self.dtype):
                logits = self.model(x)
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), y.view(-1)
                )
            total_loss += loss.item()
            n += 1
        self.model.train()
        return total_loss / max(n, 1)

    @torch.no_grad()
    def generate_text(self, prompt: str, max_tokens: int = 200,
                      temperature: float = 0.8, top_k: int = 50) -> str:
        """Generate text using the current model state."""
        if self.model is None:
            return "[No model loaded]"

        was_training = self.model.training
        result = generate(self.model, prompt, max_tokens, temperature, top_k, self.device)
        if was_training:
            self.model.train()
        return result

    @torch.no_grad()
    def run_validation(self) -> float:
        """Run validation on demand and return loss."""
        if self.model is None:
            self.log("Validation failed: no model loaded")
            return -1.0
        # Lazy-init val_loader if it was lost (e.g., after stop + load checkpoint)
        if self.val_loader is None:
            try:
                self._ensure_data_loaders()
            except Exception as e:
                self.log(f"Validation failed: could not initialize data loader: {e}")
                return -1.0
        val_loss = self._evaluate()
        self.metrics.val_losses.append((self.current_step, round(val_loss, 4)))
        self.log(f"Validation loss: {val_loss:.4f}")
        return val_loss
