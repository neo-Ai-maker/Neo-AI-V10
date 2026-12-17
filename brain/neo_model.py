
import torch
import torch.nn as nn
from torch.nn import functional as F

class NeoConfig:
    vocab_size = 256
    block_size = 128
    embedding_dim = 256
    num_heads = 4
    num_layers = 4
    hidden_units = 1023
    dropout = 0.1

class NeoBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            config.embedding_dim,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(config.embedding_dim)
        self.norm2 = nn.LayerNorm(config.embedding_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.embedding_dim, config.hidden_units),
            nn.GELU(),
            nn.Linear(config.hidden_units, config.embedding_dim),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        length = x.size(1)
        mask = torch.triu(
            torch.ones(length, length, device=x.device),
            diagonal=1
        ).bool()

        attended, _ = self.attention(
            x, x, x, attn_mask=mask,
            need_weights=False
        )
        x = self.norm1(x + attended)
        return self.norm2(x + self.feed_forward(x))

class NeoTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position = nn.Embedding(config.block_size, config.embedding_dim)
        self.blocks = nn.ModuleList([
            NeoBlock(config) for _ in range(config.num_layers)
        ])
        self.norm = nn.LayerNorm(config.embedding_dim)
        self.output = nn.Linear(config.embedding_dim, config.vocab_size)

    def forward(self, idx):
        _, length = idx.shape
        positions = torch.arange(length, device=idx.device)
        x = self.token(idx) + self.position(positions)

        for block in self.blocks:
            x = block(x)

        return self.output(self.norm(x))
 
