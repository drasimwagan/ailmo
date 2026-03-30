"""
Data pipeline for ailmo.

Handles:
1. Downloading/preparing a small text dataset (TinyShakespeare for smoke testing)
2. Tokenizing with tiktoken (GPT-2 BPE tokenizer)
3. Saving as memory-mapped binary files for fast loading
4. A PyTorch Dataset that serves random chunks of context_length tokens
"""

import os
import numpy as np
import tiktoken
import torch
from torch.utils.data import Dataset

from configs import ModelConfig


def get_tokenizer():
    """Get the GPT-2 tokenizer via tiktoken."""
    return tiktoken.get_encoding("gpt2")


def download_tiny_shakespeare(data_dir: str = "data") -> str:
    """Download TinyShakespeare (~1MB) for smoke testing."""
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, "tiny_shakespeare.txt")
    if not os.path.exists(filepath):
        import urllib.request
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        print(f"Downloading TinyShakespeare to {filepath}...")
        urllib.request.urlretrieve(url, filepath)
    return filepath


def prepare_dataset(text_path: str, data_dir: str = "data", val_fraction: float = 0.05):
    """Tokenize a text file and save as train/val binary files.

    The binary files are numpy arrays of uint16 token IDs, memory-mapped
    for fast random access during training.
    """
    enc = get_tokenizer()

    print(f"Reading {text_path}...")
    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Tokenizing {len(text):,} characters...")
    tokens = enc.encode(text, allowed_special=set())
    tokens = np.array(tokens, dtype=np.uint16)  # GPT-2 vocab < 65535, so uint16 is fine
    print(f"Total tokens: {len(tokens):,}")

    # Split into train and val
    split_idx = int(len(tokens) * (1 - val_fraction))
    train_tokens = tokens[:split_idx]
    val_tokens = tokens[split_idx:]

    # Save as binary
    train_path = os.path.join(data_dir, "train.bin")
    val_path = os.path.join(data_dir, "val.bin")
    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)

    print(f"Train: {len(train_tokens):,} tokens -> {train_path}")
    print(f"Val:   {len(val_tokens):,} tokens -> {val_path}")
    return train_path, val_path


class TokenDataset(Dataset):
    """Dataset that serves random chunks of tokens from a binary file.

    Each item is a (input, target) pair where target is input shifted by 1.
    Uses memory-mapping so the full dataset doesn't need to fit in RAM
    (important when scaling to larger datasets later).
    """
    def __init__(self, bin_path: str, context_length: int):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.context_length = context_length

    def __len__(self) -> int:
        # Number of non-overlapping chunks (conservative estimate)
        return max(1, (len(self.data) - 1) // self.context_length)

    def __getitem__(self, idx: int):
        # Random offset for each access — gives us effectively infinite data variety
        # even from a small corpus (each epoch sees different chunk boundaries)
        start = torch.randint(0, len(self.data) - self.context_length - 1, (1,)).item()
        chunk = torch.from_numpy(self.data[start:start + self.context_length + 1].astype(np.int64))
        x = chunk[:-1]   # input:  tokens [0, 1, ..., T-1]
        y = chunk[1:]     # target: tokens [1, 2, ..., T]
        return x, y


# ---------------------------------------------------------------------------
# CLI: prepare a dataset
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        text_path = sys.argv[1]
    else:
        # Default: download and prepare TinyShakespeare
        text_path = download_tiny_shakespeare()

    prepare_dataset(text_path)
    print("\nDone! You can now train with: python train.py")

    # Quick test
    config = ModelConfig()
    ds = TokenDataset("data/train.bin", config.context_length)
    x, y = ds[0]
    print(f"\nDataset test: {len(ds)} chunks, sample shape: x={x.shape}, y={y.shape}")
