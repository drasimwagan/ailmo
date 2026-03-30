"""
ailmo: A 100M parameter LLM from scratch.

Architecture: OLMo2-style decoder-only transformer
- RMSNorm (no bias)
- Rotary Position Embeddings (RoPE)
- Multi-Head Attention with QK norm
- SwiGLU feed-forward
- Reordered norm (post-sublayer, pre-residual)

This file contains the complete model implementation, bottom-up:
  1. RMSNorm        — normalization layer
  2. RoPE           — positional encoding via rotation
  3. Attention      — multi-head self-attention with QK norm
  4. SwiGLUFFN      — gated feed-forward network
  5. TransformerBlock — one layer of the transformer (attention + FFN)
  6. LLM            — the full language model

Reference: OLMo2 (Allen AI, 2025) — https://arxiv.org/abs/2501.00656
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import ModelConfig


# ---------------------------------------------------------------------------
# 1. RMSNorm — Root Mean Square Layer Normalization
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    RMSNorm is a simplified alternative to LayerNorm used in modern LLMs
    (Llama, OLMo2, Gemma). It normalizes by the root-mean-square of the
    input rather than by mean and variance like standard LayerNorm.

    Key differences from LayerNorm:
      - No mean centering (subtracting the mean). This saves compute and
        empirically works just as well for transformer training.
      - No bias term. The only learned parameter is a per-dimension scale
        (gamma / weight), initialized to ones.
      - Fewer parameters: d params vs 2d for LayerNorm (no bias vector).

    Mathematical formula:
      RMSNorm(x) = (x / RMS(x)) * gamma
      where RMS(x) = sqrt(mean(x^2) + eps)

    The eps (epsilon) value prevents division by zero. We use 1e-6 which
    is the OLMo2 default. Some models use 1e-5 (Llama) — the choice
    affects numerical stability vs. precision.

    Implementation note: We upcast to float32 before computing the RMS
    because bf16 has limited precision (only ~3 decimal digits), and
    squaring + averaging can lose significant precision in low-precision
    formats. After normalizing, we cast back to the original dtype.

    Args:
        dim: The dimension to normalize over (last dimension of input).
        eps: Small constant for numerical stability. Default 1e-6.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        # Learned per-dimension scale factor, starts at 1.0 (identity)
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Save original dtype (likely bf16) so we can cast back after normalizing
        dtype = x.dtype
        # Upcast to float32: bf16 squaring can overflow or lose precision
        x = x.float()
        # RMS(x) = sqrt(mean(x_i^2) + eps)
        # keepdim=True so we can broadcast the division across the last dimension
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        # Normalize: each element divided by the RMS of its vector
        x = x / rms
        # Scale by learned weight and cast back to original precision
        return (x * self.weight).to(dtype)


# ---------------------------------------------------------------------------
# 2. Rotary Position Embeddings (RoPE)
# ---------------------------------------------------------------------------

def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 500_000.0) -> torch.Tensor:
    """Precompute the complex rotation factors for Rotary Position Embeddings.

    RoPE (Su et al., 2021) encodes position by rotating query and key vectors
    in attention. Instead of adding a position vector to the embeddings (like
    in the original Transformer), RoPE rotates pairs of dimensions by angles
    that depend on position. This elegantly encodes RELATIVE position because:

      dot(rotate(q, pos_m), rotate(k, pos_n)) depends only on (m - n)

    The rotation angle for position m and dimension pair i is:
      angle(m, i) = m * freq_i
      where freq_i = theta^(-2i / d)

    Lower-indexed dimensions rotate slowly (low frequency), capturing long-range
    position. Higher-indexed dimensions rotate quickly (high frequency), capturing
    fine-grained local position. This is analogous to how different digits in a
    number represent different scales.

    We use theta=500,000 (OLMo2 default). The original RoPE paper used theta=10,000.
    Higher theta extends the effective context length because frequencies are lower,
    meaning the model doesn't "wrap around" as quickly. OLMo2 uses 500k for
    contexts up to 4096+ tokens.

    The precomputed values are complex exponentials:
      e^(i * angle) = cos(angle) + i*sin(angle)   [Euler's formula]

    These are computed once and stored as a buffer, then sliced per sequence length.

    Args:
        head_dim: Dimension of each attention head (d_k). Must be even.
        max_seq_len: Maximum sequence length to precompute for.
        theta: Base frequency. Higher = better long-range, lower = better local.

    Returns:
        Complex tensor of shape (max_seq_len, head_dim/2) containing rotation factors.
    """
    # Compute frequency for each dimension pair index i in [0, head_dim/2)
    # freq_i = 1 / (theta^(2i/d)) = theta^(-2i/d)
    # This creates a geometric progression from freq_0=1.0 to freq_{d/2-1}≈0
    dim_indices = torch.arange(0, head_dim, 2).float()  # [0, 2, 4, ..., head_dim-2]
    freqs = 1.0 / (theta ** (dim_indices / head_dim))   # shape: (head_dim/2,)

    # Create position indices: [0, 1, 2, ..., max_seq_len-1]
    positions = torch.arange(max_seq_len).float()

    # Outer product: angle(m, i) = position_m * freq_i
    # Result shape: (max_seq_len, head_dim/2) — one angle per position per dim pair
    angles = torch.outer(positions, freqs)

    # Convert to complex exponentials using Euler's formula: e^(i*angle)
    # torch.polar(magnitude, angle) = magnitude * e^(i*angle)
    # magnitude=1 gives unit rotations on the complex plane
    return torch.polar(torch.ones_like(angles), angles)  # complex64


def apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to a tensor.

    The key insight of RoPE is that we can represent rotation of pairs of
    real numbers as multiplication of complex numbers. For each pair of
    consecutive dimensions (x_{2i}, x_{2i+1}), we treat them as one complex
    number (x_{2i} + i*x_{2i+1}), multiply by the precomputed rotation
    e^(i*angle), and convert back to two real numbers.

    Concretely for dimension pair i at position m:
      (x_{2i} + i*x_{2i+1}) * (cos(m*freq_i) + i*sin(m*freq_i))
    expands to:
      real: x_{2i}*cos - x_{2i+1}*sin
      imag: x_{2i}*sin + x_{2i+1}*cos
    which is exactly a 2D rotation matrix applied to (x_{2i}, x_{2i+1}).

    Args:
        x: Input tensor of shape (batch, n_heads, seq_len, head_dim).
        freqs: Precomputed complex rotation factors (seq_len, head_dim/2).

    Returns:
        Rotated tensor of same shape and dtype as input.
    """
    # Step 1: Reshape head_dim into pairs and view as complex numbers.
    # (batch, heads, seq, head_dim) -> (batch, heads, seq, head_dim/2, 2)
    # The last dim of size 2 represents (real, imaginary) parts.
    # .float() because complex ops require float32.
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))

    # Step 2: Broadcast freqs from (seq, head_dim/2) to (1, 1, seq, head_dim/2)
    # so it broadcasts across batch and heads dimensions.
    freqs = freqs.unsqueeze(0).unsqueeze(0)

    # Step 3: Complex multiplication = rotation on the complex plane.
    # Then convert back to real pairs and flatten the last two dims.
    # view_as_real: (batch, heads, seq, head_dim/2) complex -> (..., head_dim/2, 2) real
    # flatten(-2): merge last two dims back to (..., head_dim)
    rotated = torch.view_as_real(x_complex * freqs).flatten(-2)

    # Cast back to original dtype (e.g., bf16)
    return rotated.to(x.dtype)


# ---------------------------------------------------------------------------
# 3. Multi-Head Attention with QK Norm
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    """Multi-Head Self-Attention with QK normalization and RoPE.

    This implements the attention mechanism used in OLMo2, which differs
    from vanilla Transformer attention in several ways:

    1. No bias in linear projections (Q, K, V, output). This is a modern
       convention from Llama/PaLM that reduces parameters without quality loss.
       Bias in attention projections adds d_model*4 parameters per layer but
       empirically doesn't help for language modeling.

    2. QK Norm (OLMo2 innovation): RMSNorm is applied to queries and keys
       AFTER projection but BEFORE RoPE. This prevents attention logits
       (q·k / sqrt(d)) from growing unbounded during training, which is
       especially important in bf16 where large values cause overflow.
       Without QK norm, training at 100M+ params in bf16 can diverge.

    3. RoPE instead of learned positional embeddings. Applied only to Q and K
       (not V), after QK norm. V doesn't need position info because it carries
       content, not position-dependent matching signals.

    4. Causal masking via scaled_dot_product_attention(is_causal=True).
       This uses Flash Attention 2 when available (O(n) memory instead of
       O(n^2)), falling back to a fused kernel otherwise. The causal mask
       ensures each token can only attend to previous tokens (autoregressive).

    Data flow:
      input x: (batch, seq_len, d_model)
        -> wq/wk/wv projections: 3x (batch, seq_len, d_model)
        -> reshape to heads: (batch, n_heads, seq_len, head_dim)
        -> QK norm on q and k
        -> RoPE rotation on q and k
        -> scaled_dot_product_attention(q, k, v, causal=True)
        -> concat heads: (batch, seq_len, d_model)
        -> wo output projection
      output: (batch, seq_len, d_model)

    Args:
        config: ModelConfig with d_model, n_heads, head_dim, norm_eps.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim  # d_model // n_heads = 512 // 8 = 64

        # Linear projections for Q, K, V, and output — all without bias
        # Each projects from d_model to d_model (= n_heads * head_dim)
        self.wq = nn.Linear(config.d_model, config.d_model, bias=False)
        self.wk = nn.Linear(config.d_model, config.d_model, bias=False)
        self.wv = nn.Linear(config.d_model, config.d_model, bias=False)
        self.wo = nn.Linear(config.d_model, config.d_model, bias=False)

        # QK Norm: separate RMSNorm for queries and keys, applied per-head.
        # Normalizes each head's query/key vector independently.
        # This is a per-head-dim norm (dim=64), not per-d_model norm.
        self.q_norm = RMSNorm(config.head_dim, eps=config.norm_eps)
        self.k_norm = RMSNorm(config.head_dim, eps=config.norm_eps)

    def forward(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, d_model).
            freqs: RoPE frequencies (seq_len, head_dim/2) complex.

        Returns:
            Output tensor (batch, seq_len, d_model).
        """
        batch, seq_len, _ = x.shape

        # Project input to Q, K, V then reshape for multi-head attention.
        # Linear: (batch, seq, d_model) -> (batch, seq, d_model)
        # View:   (batch, seq, d_model) -> (batch, seq, n_heads, head_dim)
        # Transpose: -> (batch, n_heads, seq, head_dim) for batched attention
        q = self.wq(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # QK Norm: normalize query and key vectors BEFORE applying RoPE.
        # This keeps attention logits bounded, preventing training instability.
        # Applied per-head: each (head_dim,) vector is independently normalized.
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply RoPE to Q and K (not V — value vectors don't need position encoding)
        q = apply_rope(q, freqs)
        k = apply_rope(k, freqs)

        # Scaled dot-product attention: softmax(QK^T / sqrt(d_k)) * V
        # is_causal=True generates a lower-triangular mask so each position
        # can only attend to itself and earlier positions (autoregressive LM).
        # PyTorch automatically selects Flash Attention 2 or a fused kernel.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # Concatenate heads: (batch, n_heads, seq, head_dim) -> (batch, seq, d_model)
        # transpose(1,2) moves heads back, contiguous() for memory layout, view merges
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)

        # Final linear projection to mix information across heads
        return self.wo(out)


# ---------------------------------------------------------------------------
# 4. SwiGLU Feed-Forward Network
# ---------------------------------------------------------------------------

class SwiGLUFFN(nn.Module):
    """SwiGLU (Swish-Gated Linear Unit) Feed-Forward Network.

    SwiGLU is a gated variant of the standard two-layer MLP used in
    Transformers. It was introduced by Shazeer (2020) in "GLU Variants
    Improve Transformer" and adopted by Llama, OLMo2, PaLM, and most
    modern LLMs because it consistently outperforms ReLU/GELU MLPs.

    Standard FFN (original Transformer):
      FFN(x) = W2(ReLU(W1(x)))     [2 weight matrices, 1 activation]

    SwiGLU FFN (this implementation):
      FFN(x) = W2(SiLU(W1(x)) * W3(x))   [3 weight matrices, gated]

    The three weight matrices serve different roles:
      W1 (gate projection):  d_model -> hidden_dim — produces gate values
      W3 (up projection):    d_model -> hidden_dim — produces candidate values
      W2 (down projection):  hidden_dim -> d_model — projects back down

    The gating mechanism (element-wise multiply):
      SiLU(W1(x)) * W3(x)
    allows the network to selectively pass or block information. SiLU
    (also called Swish) is: SiLU(x) = x * sigmoid(x), a smooth
    approximation of ReLU that allows small negative gradients.

    Hidden dimension sizing: To keep the parameter count comparable to a
    standard FFN with 4*d_model hidden dim (which has 2 * d * 4d = 8d^2
    params), SwiGLU uses hidden_dim ≈ (8/3)*d_model (since it has 3
    matrices: 3 * d * hidden = 8d^2 when hidden = 8d/3). OLMo2 further
    multiplies by 1.5 and rounds to a multiple of 256 for hardware
    efficiency (GPU tensor cores work best with dimensions divisible by 8/16/128/256).

    For our 100M config: hidden_dim = round_up(8/3 * 512 * 1.5, 256) = 2048.

    Args:
        config: ModelConfig with d_model and ffn_hidden_dim.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden_dim = config.ffn_hidden_dim  # 2048 for the 100M config
        # Gate projection: produces gate signal, activated by SiLU
        self.w1 = nn.Linear(config.d_model, hidden_dim, bias=False)
        # Down projection: compresses back to model dimension
        self.w2 = nn.Linear(hidden_dim, config.d_model, bias=False)
        # Up projection: produces candidate values to be gated
        self.w3 = nn.Linear(config.d_model, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, d_model).
        Returns:
            Output tensor (batch, seq_len, d_model).
        """
        # Gate: SiLU activation on W1 projection produces values in (-0.28, +inf)
        # Up: W3 projection produces raw candidate values
        # Element-wise multiply: gate controls how much of each candidate passes
        # Down: W2 projects the gated result back to d_model dimensions
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ---------------------------------------------------------------------------
# 5. Transformer Block (Reordered Norm — OLMo2 style)
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """One transformer layer with OLMo2's "reordered norm" residual connections.

    A transformer block combines self-attention (sequence mixing) with a
    feed-forward network (channel mixing), connected via residual connections
    and normalization. The placement of normalization relative to the sublayer
    and residual connection is a key architectural choice:

    Three normalization strategies:

    1. Post-norm (original Transformer, Vaswani 2017):
         x = LayerNorm(x + sublayer(x))
       Norm is applied AFTER the residual addition. This is hard to train
       for deep networks because gradients must flow through the norm.

    2. Pre-norm (GPT-2, Llama):
         x = x + sublayer(LayerNorm(x))
       Norm is applied to the INPUT of each sublayer. Stable to train,
       but the residual stream grows unbounded through layers because
       raw sublayer outputs (unnormalized) accumulate.

    3. Reordered norm (OLMo2 — THIS implementation):
         x = x + LayerNorm(sublayer(x))
       Norm is applied to the OUTPUT of the sublayer, BEFORE adding to
       the residual stream. This keeps the residual stream clean (like
       pre-norm) while also normalizing the gradient signal through
       sublayers (like post-norm). Best of both worlds.

    Signal flow in this block:
      input x
        |
        +---> attention(x) ---> attn_norm ---> + (residual add) = h
        |                                      |
        h                                      |
        |                                      |
        +---> feed_forward(h) -> ffn_norm ---> + (residual add) = output
        |                                      |
        output

    Args:
        config: ModelConfig with d_model, n_heads, head_dim, norm_eps,
                and ffn_hidden_dim.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention = Attention(config)
        self.feed_forward = SwiGLUFFN(config)
        # These norms are applied to sublayer OUTPUTS (reordered norm pattern)
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)

    def forward(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, d_model).
            freqs: RoPE frequencies (seq_len, head_dim/2) complex.
        Returns:
            Output tensor (batch, seq_len, d_model).
        """
        # Reordered norm: norm(sublayer_output) is added to the residual stream.
        # attention(x) is NOT normalized on input — x goes in raw.
        # attn_norm normalizes the attention output before residual add.
        x = x + self.attn_norm(self.attention(x, freqs))
        # Same pattern for FFN: raw input, normalize output, residual add.
        x = x + self.ffn_norm(self.feed_forward(x))
        return x


# ---------------------------------------------------------------------------
# 6. Full Language Model
# ---------------------------------------------------------------------------

class LLM(nn.Module):
    """Complete decoder-only transformer language model (OLMo2 architecture).

    This is the top-level model that combines all components into a causal
    language model for next-token prediction. The architecture follows the
    OLMo2 design from Allen AI.

    Architecture overview:
      Token IDs -> Embedding -> [TransformerBlock x N] -> RMSNorm -> Linear -> Logits

    Key design choices:
      - No learned positional embeddings. Position is encoded entirely by
        RoPE applied inside each attention layer. This means the embedding
        layer is just a lookup table mapping token IDs to vectors.
      - No weight tying between token embedding and LM head. Some models
        (GPT-2, BERT) share the embedding matrix with the output projection
        to save parameters. OLMo2 uses separate weights, which gives the
        model more capacity but roughly doubles the embedding parameter count.
      - RoPE frequencies are precomputed once and stored as a non-persistent
        buffer (not saved in state_dict, recomputed on load). This avoids
        wasting checkpoint space on deterministic values.

    Weight initialization (OLMo2/GPT-2 convention):
      - All linear layers: normal(mean=0, std=0.02)
      - All embeddings: normal(mean=0, std=0.02)
      - The std=0.02 value is empirically effective. Too large (>0.1) causes
        exploding gradients at init; too small (<0.001) causes vanishing
        gradients. 0.02 is a sweet spot used across GPT-2/3, Llama, OLMo.

    Parameter count breakdown for the 100M config (d=512, L=12, V=50304):
      - Token embedding:    V * d       = 50304 * 512    = 25.8M
      - Per block:
          Attention (Wq+Wk+Wv+Wo):  4 * d * d = 4 * 512^2 = 1.05M
          QK norms:                  2 * head_dim = 128    = ~0
          SwiGLU (W1+W2+W3):        3 * d * hidden = 3 * 512 * 2048 = 3.15M
          Block norms:               2 * d = 1024          = ~0
          Total per block: ~4.2M
      - 12 blocks:                                        = 50.3M
      - Final norm:          d = 512                      = ~0
      - LM head:             d * V = 512 * 50304          = 25.8M
      - TOTAL: ~101.8M parameters

    Args:
        config: ModelConfig containing all hyperparameters.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token embedding: maps integer token IDs to dense vectors.
        # No positional embedding needed — RoPE handles position in attention.
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)

        # Stack of N identical transformer blocks (each has attention + FFN)
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])

        # Final RMSNorm before the output projection.
        # Needed because the reordered-norm blocks normalize sublayer outputs,
        # but the final block's output goes directly to lm_head without
        # another sublayer to normalize through.
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)

        # Language model head: projects from d_model to vocabulary size.
        # No bias (OLMo2 convention). No weight tying with token_emb.
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Precompute RoPE rotation frequencies for the full context length.
        # persistent=False means this buffer is NOT saved in state_dict —
        # it's deterministically recomputed from config, so saving it would
        # just waste checkpoint space.
        self.register_buffer(
            "rope_freqs",
            precompute_rope_freqs(config.head_dim, config.context_length, config.rope_theta),
            persistent=False,
        )

        # Initialize all weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights following OLMo2/GPT-2 conventions.

        All linear and embedding weights are drawn from N(0, 0.02).
        This standard deviation is small enough to prevent exploding
        activations at initialization, but large enough that the model
        can learn meaningful representations quickly. Biases (if any
        existed) would be initialized to zero.
        """
        std = 0.02
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Run the forward pass of the language model.

        Takes integer token IDs and produces logits (unnormalized scores)
        over the vocabulary for each position. During training, these logits
        are compared against the target tokens using cross-entropy loss.
        During generation, the logits at the last position are used to
        sample or select the next token.

        Args:
            tokens: Integer tensor of shape (batch, seq_len) containing
                    token IDs in range [0, vocab_size).

        Returns:
            Logits tensor of shape (batch, seq_len, vocab_size). Each
            position's logits represent the model's prediction for the
            NEXT token at that position.
        """
        batch, seq_len = tokens.shape

        # Guard: sequence must fit within the precomputed RoPE context
        assert seq_len <= self.config.context_length, \
            f"Sequence length {seq_len} exceeds context length {self.config.context_length}"

        # Look up token embeddings: (batch, seq) -> (batch, seq, d_model)
        x = self.token_emb(tokens)

        # Slice the precomputed RoPE frequencies to match this sequence length.
        # Full buffer is (context_length, head_dim/2), we only need (seq_len, head_dim/2).
        freqs = self.rope_freqs[:seq_len]

        # Pass through all transformer blocks sequentially.
        # Each block refines the representations via attention and FFN.
        for block in self.blocks:
            x = block(x, freqs)

        # Final normalization (required because the last block's reordered norm
        # normalizes the sublayer output, but the residual stream is still raw)
        x = self.final_norm(x)

        # Project to vocabulary size to get per-token logits
        logits = self.lm_head(x)
        return logits

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    config = ModelConfig()
    model = LLM(config)
    print(f"Model parameters: {model.count_parameters():,}")
    print(f"  d_model={config.d_model}, n_layers={config.n_layers}, n_heads={config.n_heads}")
    print(f"  head_dim={config.head_dim}, ffn_hidden={config.ffn_hidden_dim}")
    print(f"  vocab_size={config.vocab_size}, context_length={config.context_length}")

    # Test forward pass
    dummy = torch.randint(0, config.vocab_size, (2, 128))
    logits = model(dummy)
    print(f"  Input: {dummy.shape} -> Output: {logits.shape}")
    print("Model OK!")
