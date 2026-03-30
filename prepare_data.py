"""
Data preparation for ailmo.

Downloads and tokenizes datasets into binary format for training.
Supports:
  - TinyShakespeare (default, ~340K tokens, for smoke testing)
  - FineWeb-Edu (configurable size, for real training)

Usage:
  python prepare_data.py                                    # TinyShakespeare
  python prepare_data.py --dataset fineweb-edu              # FineWeb-Edu, 1GB
  python prepare_data.py --dataset fineweb-edu --size 5     # FineWeb-Edu, 5GB
  python prepare_data.py --dataset fineweb-edu --output data/fineweb/
"""

import argparse
import json
import os
import time
import numpy as np
import tiktoken

from data import download_tiny_shakespeare, prepare_dataset


def prepare_fineweb_edu(data_dir: str = "data", size_gb: float = 1.0, val_fraction: float = 0.02):
    """Download and tokenize a subset of FineWeb-Edu from HuggingFace.

    FineWeb-Edu is a high-quality, educationally-focused subset of web text
    curated by HuggingFace. It was filtered from the 15T-token FineWeb corpus
    using a Llama-3 70B classifier trained to identify educational content.

    We stream the dataset so we only download what we need (no multi-TB download).
    Tokenization uses the GPT-2 BPE tokenizer (50257 vocab, same as our model).

    Args:
        data_dir: Output directory for .bin files.
        size_gb: Approximate size in GB of raw text to process.
                 ~1GB ≈ 250M tokens. For a 100M model, 1-5GB is reasonable.
        val_fraction: Fraction of data to reserve for validation.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: 'datasets' package not installed.")
        print("Run: pip install datasets")
        return

    os.makedirs(data_dir, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")

    # Estimate target tokens: ~250M tokens per GB of raw text
    target_tokens = int(size_gb * 250_000_000)
    print(f"Target: ~{target_tokens:,} tokens ({size_gb} GB of text)")
    print("Streaming FineWeb-Edu from HuggingFace...")

    # Use the 10BT sample (smallest predefined subset)
    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    all_tokens = []
    token_count = 0
    doc_count = 0
    t0 = time.time()

    for doc in dataset:
        tokens = enc.encode(doc["text"], allowed_special=set())
        all_tokens.extend(tokens)
        token_count += len(tokens)
        doc_count += 1

        if doc_count % 5000 == 0:
            elapsed = time.time() - t0
            rate = token_count / elapsed if elapsed > 0 else 0
            pct = min(100, token_count / target_tokens * 100)
            print(f"  {doc_count:,} docs | {token_count:,} tokens ({pct:.1f}%) | "
                  f"{rate:,.0f} tok/s")

        if token_count >= target_tokens:
            break

    elapsed = time.time() - t0
    print(f"\nProcessed {doc_count:,} documents, {token_count:,} tokens in {elapsed:.1f}s")

    # Convert to uint16 array (GPT-2 vocab = 50257 < 65535)
    tokens_array = np.array(all_tokens, dtype=np.uint16)

    # Split train / val
    split_idx = int(len(tokens_array) * (1 - val_fraction))
    train_tokens = tokens_array[:split_idx]
    val_tokens = tokens_array[split_idx:]

    # Save binary files
    train_path = os.path.join(data_dir, "train.bin")
    val_path = os.path.join(data_dir, "val.bin")
    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)

    # Save metadata
    metadata = {
        "dataset": "fineweb-edu",
        "subset": "sample-10BT",
        "documents": doc_count,
        "train_tokens": int(len(train_tokens)),
        "val_tokens": int(len(val_tokens)),
        "total_tokens": int(len(tokens_array)),
        "tokenizer": "gpt2",
        "target_size_gb": size_gb,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path = os.path.join(data_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nTrain: {len(train_tokens):,} tokens -> {train_path}")
    print(f"Val:   {len(val_tokens):,} tokens -> {val_path}")
    print(f"Meta:  {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare training data for ailmo")
    parser.add_argument("--dataset", choices=["tiny_shakespeare", "fineweb-edu"],
                        default="tiny_shakespeare",
                        help="Dataset to prepare (default: tiny_shakespeare)")
    parser.add_argument("--size", type=float, default=1.0,
                        help="Size in GB for FineWeb-Edu (default: 1.0)")
    parser.add_argument("--output", type=str, default="data",
                        help="Output directory (default: data/)")
    parser.add_argument("--val-fraction", type=float, default=0.02,
                        help="Fraction for validation (default: 0.02)")
    args = parser.parse_args()

    if args.dataset == "tiny_shakespeare":
        text_path = download_tiny_shakespeare(args.output)
        prepare_dataset(text_path, args.output, args.val_fraction)
    elif args.dataset == "fineweb-edu":
        prepare_fineweb_edu(args.output, args.size, args.val_fraction)

    print("\nDone!")


if __name__ == "__main__":
    main()
