"""Transformer architecture implementation (encoder-decoder model).

This module implements the complete transformer architecture from the paper
"Attention Is All You Need" (Vaswani et al., 2017), adapted for the YouTube
TED Talk translation task. It includes all core components: multi-head attention,
positional encoding, feed-forward networks, and residual connections.

Architecture Components:
    - LayerNormalization: Layer normalization with learnable parameters
    - FeedForwardBlock: Position-wise feed-forward network
    - InputEmbeddings: Token embeddings with scaling
    - PositionalEncoding: Sinusoidal positional encodings
    - ResidualConnection: Skip connections with layer norm
    - MultiHeadAttentionBlock: Multi-head scaled dot-product attention
    - EncoderBlock/Encoder: Encoder stack with self-attention
    - DecoderBlock/Decoder: Decoder stack with self and cross-attention
    - ProjectionLayer: Output projection to vocabulary
    - Transformer: Complete encoder-decoder model
    - build_transformer: Factory function with Xavier initialization

Model Configuration:
    Default parameters follow the base model from the paper:
    - d_model=512: Model dimension
    - N=6: Number of encoder/decoder layers
    - h=8: Number of attention heads
    - d_ff=2048: Feed-forward hidden dimension
    - dropout=0.1: Dropout rate

Note:
    This implementation is optimized for Apple Silicon (MPS device) with
    device assignments hardcoded in layer initialization. For other devices,
    modifications may be needed.

Example:
    >>> from tia.transformers.youtube import build_transformer
    >>>
    >>> # Build transformer with custom parameters
    >>> model = build_transformer(
    ...     vocab_size=30000,
    ...     seq_len=256,
    ...     d_model=512,
    ...     N=6,
    ...     h=8,
    ...     dropout=0.1,
    ...     d_ff=2048
    ... )
    >>>
    >>> # Forward pass
    >>> encoder_out = model.encode(src, src_mask)
    >>> decoder_out = model.decode(encoder_out, src_mask, tgt, tgt_mask)
    >>> logits = model.project(decoder_out)
"""

import math

import torch
import torch.nn as nn


class LayerNormalization(nn.Module):
    """Layer normalization with learnable parameters.

    Args:
        features: Number of features (embedding dimension)
        eps: Small constant for numerical stability
    """

    def __init__(
        self, features: int, eps: float = 10**-6, device=torch.device("cpu")
    ) -> None:
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(
            torch.ones(features, device=device)
        )  # alpha is a learnable parameter
        self.bias = nn.Parameter(
            torch.zeros(features, device=device)
        )  # bias is a learnable parameter

    def forward(self, x):
        # x: (batch, seq_len, hidden_size)
        # Keep the dimension for broadcasting
        mean = x.mean(dim=-1, keepdim=True)  # (batch, seq_len, 1)
        # Keep the dimension for broadcasting
        std = x.std(dim=-1, keepdim=True)  # (batch, seq_len, 1)
        # eps is to prevent dividing by zero or when std is very small
        return self.alpha * (x - mean) / (std + self.eps) + self.bias


class FeedForwardBlock(nn.Module):
    """Position-wise feed-forward network.

    Args:
        d_model: Model embedding dimension
        d_ff: Feed-forward hidden dimension
        dropout: Dropout probability
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float, device) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff, device=device)  # w1 and b1
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model, device=device)  # w2 and b2

    def forward(self, x):
        # (batch, seq_len, d_model) --> (batch, seq_len, d_ff) --> (batch, seq_len, d_model)
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))


class InputEmbeddings(nn.Module):
    """Token embedding layer with scaled embeddings.

    Args:
        d_model: Embedding dimension
        vocab_size: Vocabulary size
    """

    def __init__(self, d_model: int, vocab_size: int, device) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model, device=device)

    def forward(self, x):
        # (batch, seq_len) --> (batch, seq_len, d_model)
        # Multiply by sqrt(d_model) to scale the embeddings according to the paper
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """Positional encoding using sine and cosine functions.

    Args:
        d_model: Model embedding dimension
        seq_len: Maximum sequence length
        dropout: Dropout probability
    """

    def __init__(self, d_model: int, seq_len: int, dropout: float, device) -> None:
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)
        # Create a matrix of shape (seq_len, d_model)
        pe = torch.zeros(seq_len, d_model)
        # Create a vector of shape (seq_len)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(
            1
        )  # (seq_len, 1)
        # Create a vector of shape (d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # (d_model / 2)
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(
            position * div_term
        )  # sin(position * (10000 ** (2i / d_model))
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(
            position * div_term
        )  # cos(position * (10000 ** (2i / d_model))
        # Add a batch dimension to the positional encoding
        pe = pe.unsqueeze(0).to(device)  # (1, seq_len, d_model)
        # Register the positional encoding as a buffer
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + (self.pe[:, : x.shape[1], :]).requires_grad_(
            False
        )  # (batch, seq_len, d_model)
        return self.dropout(x)


class ResidualConnection(nn.Module):
    """Residual connection with layer normalization.

    Args:
        features: Number of features
        dropout: Dropout probability
    """

    def __init__(self, features: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(features)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class MultiHeadAttentionBlock(nn.Module):
    """Multi-head attention mechanism.

    Args:
        d_model: Model embedding dimension
        h: Number of attention heads
        dropout: Dropout probability
    """

    def __init__(self, d_model: int, h: int, dropout: float, device) -> None:
        super().__init__()
        self.d_model = d_model  # Embedding vector size
        self.h = h  # Number of heads
        # Make sure d_model is divisible by h
        assert d_model % h == 0, "d_model is not divisible by h"

        self.d_k = d_model // h  # Dimension of vector seen by each head
        self.w_q = nn.Linear(d_model, d_model, bias=False, device=device)  # Wq
        self.w_k = nn.Linear(d_model, d_model, bias=False, device=device)  # Wk
        self.w_v = nn.Linear(d_model, d_model, bias=False, device=device)  # Wv
        self.w_o = nn.Linear(d_model, d_model, bias=False, device=device)  # Wo
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        """Compute scaled dot-product attention.

        Args:
            query: Query tensor
            key: Key tensor
            value: Value tensor
            mask: Attention mask
            dropout: Dropout layer

        Returns:
            Tuple of (attention_output, attention_scores)
        """
        d_k = query.shape[-1]
        # Just apply the formula from the paper
        # (batch, h, seq_len, d_k) --> (batch, h, seq_len, seq_len)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            # Write a very low value (indicating -inf) to the positions where mask == 0
            attention_scores.masked_fill_(mask == 0, -1e9)
        attention_scores = attention_scores.softmax(
            dim=-1
        )  # (batch, h, seq_len, seq_len) # Apply softmax
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        # (batch, h, seq_len, seq_len) --> (batch, h, seq_len, d_k)
        # return attention scores which can be used for visualization
        return (attention_scores @ value), attention_scores

    def forward(self, q, k, v, mask):
        query = self.w_q(q)  # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        key = self.w_k(k)  # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        value = self.w_v(v)  # (batch, seq_len, d_model) --> (batch, seq_len, d_model)

        # (batch, seq_len, d_model) --> (batch, seq_len, h, d_k) --> (batch, h, seq_len, d_k)
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(
            1, 2
        )
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(
            1, 2
        )

        # Calculate attention
        x, self.attention_scores = MultiHeadAttentionBlock.attention(
            query, key, value, mask, self.dropout
        )

        # Combine all the heads together
        # (batch, h, seq_len, d_k) --> (batch, seq_len, h, d_k) --> (batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        # Multiply by Wo
        # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        return self.w_o(x)


class EncoderBlock(nn.Module):
    """Single encoder block with self-attention and feed-forward layers.

    Args:
        features: Number of features
        self_attention_block: Multi-head self-attention block
        feed_forward_block: Feed-forward block
        dropout: Dropout probability
    """

    def __init__(
        self,
        features: int,
        self_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList(
            [ResidualConnection(features, dropout) for _ in range(2)]
        )

    def forward(self, x, src_mask):
        x = self.residual_connections[0](
            x, lambda x: self.self_attention_block(x, x, x, src_mask)
        )
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x


class Encoder(nn.Module):
    """Stack of encoder blocks.

    Args:
        features: Number of features
        layers: ModuleList of encoder blocks
    """

    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class DecoderBlock(nn.Module):
    """Single decoder block with self-attention, cross-attention, and feed-forward.

    Args:
        features: Number of features
        self_attention_block: Multi-head self-attention block
        cross_attention_block: Multi-head cross-attention block
        feed_forward_block: Feed-forward block
        dropout: Dropout probability
    """

    def __init__(
        self,
        features: int,
        self_attention_block: MultiHeadAttentionBlock,
        cross_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList(
            [ResidualConnection(features, dropout) for _ in range(3)]
        )

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        x = self.residual_connections[0](
            x, lambda x: self.self_attention_block(x, x, x, tgt_mask)
        )
        x = self.residual_connections[1](
            x,
            lambda x: self.cross_attention_block(
                x, encoder_output, encoder_output, src_mask
            ),
        )
        x = self.residual_connections[2](x, self.feed_forward_block)
        return x


class Decoder(nn.Module):
    """Stack of decoder blocks.

    Args:
        features: Number of features
        layers: ModuleList of decoder blocks
    """

    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)


class ProjectionLayer(nn.Module):
    """Linear projection layer to vocabulary space.

    Args:
        d_model: Model embedding dimension
        vocab_size: Vocabulary size
    """

    def __init__(self, d_model, vocab_size, device) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size, device=device)

    def forward(self, x) -> None:
        # (batch, seq_len, d_model) --> (batch, seq_len, vocab_size)
        return self.proj(x)


class Transformer(nn.Module):
    """Complete transformer model (encoder-decoder architecture).

    Args:
        encoder: Encoder module
        decoder: Decoder module
        embed: Input embeddings
        pos_enc: Positional encoding
        projection_layer: Output projection layer
    """

    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        embed: InputEmbeddings,
        pos_enc: PositionalEncoding,
        projection_layer: ProjectionLayer,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.embed = embed
        self.pos_enc = pos_enc
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        """Encode source sequence.

        Args:
            src: Source token IDs
            src_mask: Source attention mask

        Returns:
            Encoded representations
        """
        # (batch, seq_len, d_model)
        src = self.embed(src)
        src = self.pos_enc(src)
        return self.encoder(src, src_mask)

    def decode(
        self,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor,
        tgt: torch.Tensor,
        tgt_mask: torch.Tensor,
    ):
        """Decode target sequence given encoder output.

        Args:
            encoder_output: Encoder output representations
            src_mask: Source attention mask
            tgt: Target token IDs
            tgt_mask: Target attention mask

        Returns:
            Decoded representations
        """
        # (batch, seq_len, d_model)
        tgt = self.embed(tgt)
        tgt = self.pos_enc(tgt)
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)

    def project(self, x):
        """Project decoder output to vocabulary space.

        Args:
            x: Decoder output

        Returns:
            Logits over vocabulary
        """
        # (batch, seq_len, vocab_size)
        return self.projection_layer(x)

    def forward(
        self,
        encoder_input: torch.Tensor,
        decoder_input: torch.Tensor,
        encoder_mask: torch.Tensor,
        decoder_mask: torch.Tensor,
    ):
        # Run the tensors through the encoder, decoder and theprojection layer
        encoder_output = self.encode(encoder_input, encoder_mask)
        decoder_output = self.decode(
            encoder_output, encoder_mask, decoder_input, decoder_mask
        )
        return self.project(decoder_output)


def build_transformer(
    vocab_size: int,
    seq_len: int,
    *,
    d_model: int = 512,
    d_ff: int = 2048,
    n_layers: int = 6,
    n_heads: int = 8,
    dropout: float = 0.1,
    device=torch.device("cpu"),
) -> Transformer:
    """Build complete transformer model with Xavier initialization.

    Args:
        vocab_size: Vocabulary size
        seq_len: Maximum sequence length
        d_model: Model embedding dimension (default: 512)
        N: Number of encoder/decoder blocks (default: 6)
        h: Number of attention heads (default: 8)
        dropout: Dropout probability (default: 0.1)
        d_ff: Feed-forward hidden dimension (default: 2048)

    Returns:
        Initialized transformer model
    """
    # Create the embedding layers
    src_embed = InputEmbeddings(d_model, vocab_size, device=device)

    # Create the positional encoding layers
    src_pos = PositionalEncoding(d_model, seq_len, dropout, device=device)

    # Create the encoder blocks
    encoder_blocks = []
    for _ in range(n_layers):
        encoder_self_attention_block = MultiHeadAttentionBlock(
            d_model, n_heads, dropout, device=device
        )
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout, device=device)
        encoder_block = EncoderBlock(
            d_model, encoder_self_attention_block, feed_forward_block, dropout
        )
        encoder_blocks.append(encoder_block)

    # Create the decoder blocks
    decoder_blocks = []
    for _ in range(n_layers):
        decoder_self_attention_block = MultiHeadAttentionBlock(
            d_model, n_heads, dropout, device=device
        )
        decoder_cross_attention_block = MultiHeadAttentionBlock(
            d_model, n_heads, dropout, device=device
        )
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout, device)
        decoder_block = DecoderBlock(
            d_model,
            decoder_self_attention_block,
            decoder_cross_attention_block,
            feed_forward_block,
            dropout,
        )
        decoder_blocks.append(decoder_block)

    # Create the encoder and decoder
    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))
    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))

    # Create the projection layer
    projection_layer = ProjectionLayer(d_model, vocab_size, device=device)

    # Create the transformer
    transformer = Transformer(encoder, decoder, src_embed, src_pos, projection_layer)

    # Initialize the parameters
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer
