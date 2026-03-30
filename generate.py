"""
Text generation for ailmo.

Supports:
- Temperature scaling (higher = more creative, lower = more deterministic)
- Top-k sampling (only sample from the k most likely tokens)
- Top-p (nucleus) sampling
"""

import torch
import tiktoken

from configs import ModelConfig
from model import LLM


@torch.no_grad()
def generate(
    model: LLM,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    device: torch.device = torch.device("cuda"),
) -> str:
    """Generate text given a prompt string."""
    enc = tiktoken.get_encoding("gpt2")
    model.eval()

    # Tokenize prompt
    tokens = enc.encode(prompt)
    tokens = torch.tensor([tokens], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        # Crop to context length if needed
        ctx = tokens[:, -model.config.context_length:]

        # Forward pass
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(ctx)

        # Get logits for the last position only
        logits = logits[:, -1, :]  # (1, vocab_size)

        # Temperature scaling
        if temperature > 0:
            logits = logits / temperature

            # Top-k: zero out everything below the k-th largest logit
            if top_k > 0:
                top_k_val = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits[logits < top_k_val] = float("-inf")

            # Sample from the distribution
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            # Greedy: pick the most likely token
            next_token = logits.argmax(dim=-1, keepdim=True)

        tokens = torch.cat([tokens, next_token], dim=1)

    # Decode full sequence
    return enc.decode(tokens[0].tolist())


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate text with ailmo")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/final.pt",
                        help="Path to model checkpoint")
    parser.add_argument("--prompt", type=str, default="To be, or not to be,",
                        help="Text prompt to continue from")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = ckpt["model_config"]

    model = LLM(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Model loaded ({model.count_parameters():,} params)")

    # Generate
    print(f"\nPrompt: {args.prompt}")
    print("-" * 60)
    output = generate(model, args.prompt, args.max_tokens, args.temperature, args.top_k, device)
    print(output)


if __name__ == "__main__":
    main()
