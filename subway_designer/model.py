"""Permutation-equivariant graph Transformer; predicts coordinate noise, never edges."""
import math
import torch
from torch import nn
import torch.nn.functional as F

def residual_add(x, branch, stable):
    # Bound the RMS contribution of each branch. Gradient clipping alone does
    # not prevent forward activations from growing and hiding node differences.
    if stable:
        branch = .1 * F.layer_norm(branch, (branch.shape[-1],))
    return x + branch

class RelationAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.adj_bias = nn.Parameter(torch.ones(heads))
        self.route_bias = nn.Parameter(torch.zeros(heads))

    def forward(self, x, batch):
        b, n, _ = x.shape
        bias = (batch['adjacency'][:, None] * self.adj_bias[None, :, None, None]
                + batch['same_route'][:, None] * self.route_bias[None, :, None, None])
        if 'continuation' in batch:
            bias = bias + .5*batch['continuation'][:,None]*self.route_bias[None,:,None,None]
        bias = bias.masked_fill(~batch['valid'][:, None, None, :], float('-inf'))
        return self.attn(x, x, x, attn_mask=bias.reshape(b * self.heads, n, n), need_weights=False)[0]

class EncoderBlock(nn.Module):
    def __init__(self, width, heads, dropout, stable=False):
        super().__init__()
        self.stable = stable
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = RelationAttention(width, heads, dropout)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width))

    def forward(self, x, batch):
        x = residual_add(x, self.attn(self.n1(x), batch), self.stable)
        x = residual_add(x, self.mlp(self.n2(x)), self.stable)
        return x * batch['valid'][..., None]

class DenoiserBlock(nn.Module):
    def __init__(self, width, heads, dropout, stable=False):
        super().__init__()
        self.stable = stable
        self.n1, self.n2, self.n3 = [nn.LayerNorm(width) for _ in range(3)]
        self.self_attn = RelationAttention(width, heads, dropout)
        self.cross_attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.time_scale_shift = nn.Linear(width, width * 2)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(width * 4, width))

    def forward(self, x, condition, time, batch):
        scale, shift = self.time_scale_shift(time).chunk(2, dim=-1)
        if self.stable:
            scale, shift = .5*scale.tanh(), .5*shift.tanh()
        h = self.n1(x) * (1 + scale[:, None]) + shift[:, None]
        x = residual_add(x, self.self_attn(h, batch), self.stable)
        x = residual_add(x, self.cross_attn(self.n2(x), condition, condition,
                               key_padding_mask=~batch['valid'], need_weights=False)[0], self.stable)
        x = residual_add(x, self.mlp(self.n3(x)), self.stable)
        return x * batch['valid'][..., None]

class GraphDiffusionModel(nn.Module):
    def __init__(self, width=256, heads=8, encoder_layers=4, denoiser_layers=8, dropout=0.1, geographic_residual=False, stable_blocks=False, rich_features=False):
        super().__init__()
        if width % heads or width % 2:
            raise ValueError('width must be even and divisible by heads')
        self.width = width
        self.geographic_residual = geographic_residual
        self.stable_blocks = stable_blocks
        self.feature_embed = nn.Linear(5, width)
        self.rich_embed = nn.Linear(6,width,bias=False) if rich_features else None
        if self.rich_embed is not None:nn.init.zeros_(self.rich_embed.weight)
        self.coordinate_embed = nn.Linear(2, width)
        self.encoder = nn.ModuleList([EncoderBlock(width, heads, dropout, stable_blocks) for _ in range(encoder_layers)])
        self.encoder_norm = nn.LayerNorm(width)
        self.time_mlp = nn.Sequential(nn.Linear(width, width * 4), nn.SiLU(), nn.Linear(width * 4, width))
        self.denoiser = nn.ModuleList([DenoiserBlock(width, heads, dropout, stable_blocks) for _ in range(denoiser_layers)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
        if geographic_residual:
            # Begin with the coherent input map, then learn schematic displacements.
            nn.init.zeros_(self.output[-1].weight)
            nn.init.zeros_(self.output[-1].bias)

    def encode(self, batch):
        h = self.feature_embed(batch['features']) * batch['valid'][..., None]
        if self.rich_embed is not None:h=h+self.rich_embed(batch['rich_features'])*batch['valid'][...,None]
        for block in self.encoder:
            h = block(h, batch)
        return self.encoder_norm(h) * batch['valid'][..., None]

    def time_embedding(self, t):
        frequencies = torch.exp(-math.log(10000) * torch.arange(self.width // 2, device=t.device) / max(1, self.width // 2 - 1))
        a = t.float()[:, None] * frequencies[None]
        return self.time_mlp(torch.cat([a.cos(), a.sin()], -1))

    def forward(self, noisy, t, batch, condition=None):
        if condition is None:
            condition = self.encode(batch)
        time = self.time_embedding(t)
        if self.stable_blocks:
            time = F.layer_norm(time, (self.width,))
        h = (self.coordinate_embed(noisy) + condition) * batch['valid'][..., None]
        for block in self.denoiser:
            h = block(h, condition, time, batch)
        if self.stable_blocks:
            # Keep each station's own features accessible after graph aggregation.
            h = h + self.feature_embed(batch['features'])
            if self.rich_embed is not None:h=h+self.rich_embed(batch['rich_features'])
        result = self.output(h)
        if self.geographic_residual:
            result = result + batch['geo']
        return result * batch['valid'][..., None]

    def parameter_counts(self):
        conditioning = sum(p.numel() for module in [self.feature_embed, self.encoder, self.encoder_norm] for p in module.parameters())
        total = sum(p.numel() for p in self.parameters())
        return dict(total=total, conditioning_encoder=conditioning, denoiser_and_time=total-conditioning)
