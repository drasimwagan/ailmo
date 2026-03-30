"""Hyperparameter configurations for ailmo."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    # head_dim is derived: d_model // n_heads = 64
    vocab_size: int = 50304  # GPT-2 vocab (50257) padded to multiple of 128 for efficiency
    context_length: int = 2048
    rope_theta: float = 500_000.0
    norm_eps: float = 1e-6
    ffn_hidden_mult: float = 1.5  # multiplier for SwiGLU hidden dim
    ffn_base_mult: float = 8 / 3  # base SwiGLU ratio

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def ffn_hidden_dim(self) -> int:
        """SwiGLU hidden dim: round(base_mult * d_model * hidden_mult) to multiple of 256."""
        raw = self.ffn_base_mult * self.d_model * self.ffn_hidden_mult
        return int((raw + 255) // 256) * 256


@dataclass
class TrainConfig:
    # Optimization
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 200
    max_steps: int = 5000

    # Batching
    batch_size: int = 32  # micro batch size (sequences per step)
    gradient_accumulation_steps: int = 4  # effective batch = batch_size * grad_accum = 128

    # Precision
    dtype: str = "bfloat16"

    # Logging
    log_interval: int = 10
    eval_interval: int = 250
    save_interval: int = 1000

    # Data
    dataset_path: str = "data/train.bin"
    val_dataset_path: str = "data/val.bin"

    # Checkpoints
    checkpoint_dir: str = "checkpoints"
