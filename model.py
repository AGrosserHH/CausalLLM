"""
CausalFM: a prior-data fitted network (PFN) that does causal discovery AND effect estimation
in a single forward pass.

Input: a table of observational rows (context) + optional interventional query rows in which the
treatment is set by do(T=t) and the outcome is unknown.
Every cell is a token. Each layer alternates
  1. attention across the columns of a row   (how variables relate within a sample)
  2. attention across the rows of a column    (the distribution of a variable; queries only read context)
  3. an MLP
Outputs
  * edge head:   P(i -> j) for every pair of observed variables       (causal discovery)
  * effect head: p(y | do(t), x, data) for each query row as a histogram ("bar distribution")
                 -> CATE(x) = E[y|do(1),x] - E[y|do(0),x], ATE = mean CATE  (effect estimation)
"""
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 12
    mlp_ratio: int = 4
    feat_emb_dim: int = 32       # random per-column embedding (breaks column symmetry, TabPFN v2 trick)
    edge_dim: int = 128
    n_bins: int = 128            # bar distribution for the outcome
    y_range: float = 8.0         # bins cover [-y_range, y_range] in context-standardised outcome units
    max_features: int = 30

    def to_dict(self):
        return asdict(self)


PRESETS = {
    "smoke": dict(d_model=64, n_heads=4, n_layers=2, edge_dim=32, max_features=10),   # pipeline test
    "small": dict(d_model=192, n_heads=6, n_layers=8),                                # ~5M params
    "base":  dict(d_model=256, n_heads=8, n_layers=12),                               # ~13M params
    "large": dict(d_model=384, n_heads=8, n_layers=12),                               # ~29M params
}


class MHA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x, kv_in, mask=None):
        S, L, d = x.shape
        Lk = kv_in.shape[1]
        q = self.q(x).view(S, L, self.h, self.hd).transpose(1, 2)
        k, v = self.kv(kv_in).view(S, Lk, 2, self.h, self.hd).unbind(2)
        y = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(S, L, d))


class Layer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        d = c.d_model
        self.n1, self.attn_feat = nn.LayerNorm(d), MHA(d, c.n_heads)
        self.n2, self.attn_row = nn.LayerNorm(d), MHA(d, c.n_heads)
        self.n3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, c.mlp_ratio * d), nn.GELU(), nn.Linear(c.mlp_ratio * d, d))

    def forward(self, x, n_ctx, fmask):
        B, R, Fn, d = x.shape
        h = self.n1(x).reshape(B * R, Fn, d)
        x = x + self.attn_feat(h, h, fmask).reshape(B, R, Fn, d)
        h = self.n2(x).transpose(1, 2).reshape(B * Fn, R, d)
        x = x + self.attn_row(h, h[:, :n_ctx]).reshape(B, Fn, R, d).transpose(1, 2)
        return x + self.mlp(self.n3(x))


class CausalFM(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.cfg = c
        d = c.d_model
        self.grad_ckpt = False
        self.val_proj = nn.Linear(2, d)                 # [value, is_missing]
        self.role_emb = nn.Embedding(4, d)              # covariate / treatment / outcome / padding
        self.row_emb = nn.Embedding(2, d)               # observational context / interventional query
        self.feat_proj = nn.Linear(c.feat_emb_dim, d)
        self.layers = nn.ModuleList([Layer(c) for _ in range(c.n_layers)])
        self.norm_out = nn.LayerNorm(d)
        self.edge_src = nn.Linear(d, c.edge_dim)
        self.edge_dst = nn.Linear(d, c.edge_dim)
        self.edge_mlp = nn.Sequential(nn.GELU(), nn.Linear(c.edge_dim, c.edge_dim), nn.GELU(),
                                      nn.Linear(c.edge_dim, 1))
        self.y_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, c.n_bins))
        edges = torch.linspace(-c.y_range, c.y_range, c.n_bins + 1)
        self.register_buffer("bin_edges", edges, persistent=False)
        self.register_buffer("bin_centers", 0.5 * (edges[1:] + edges[:-1]), persistent=False)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, vals, miss, roles, feat_mask, n_ctx, y_col=None, gen=None):
        """vals/miss (B, R, F) with the first n_ctx rows = context; roles (B, F); feat_mask (B, F) bool."""
        B, R, Fn = vals.shape
        dev = vals.device
        x = self.val_proj(torch.stack([vals, miss], -1))
        x = x + self.role_emb(roles)[:, None]
        fe = torch.randn(B, Fn, self.cfg.feat_emb_dim, device=dev, generator=gen)
        x = x + self.feat_proj(fe)[:, None]
        row_type = (torch.arange(R, device=dev) >= n_ctx).long()
        x = x + self.row_emb(row_type)[None, :, None, :]
        fmask = feat_mask[:, None, :].expand(B, R, Fn).reshape(B * R, 1, 1, Fn)
        for layer in self.layers:
            if self.grad_ckpt and self.training:
                x = checkpoint(layer, x, n_ctx, fmask, use_reentrant=False)
            else:
                x = layer(x, n_ctx, fmask)
        x = self.norm_out(x)

        s = x[:, :n_ctx].mean(1)                                    # column summaries (B, F, d)
        e = self.edge_src(s)[:, :, None, :] + self.edge_dst(s)[:, None, :, :]
        edge_logits = self.edge_mlp(e).squeeze(-1)                  # (B, F, F): logit of i -> j

        y_logits = None
        if R > n_ctx and y_col is not None:
            M, d = R - n_ctx, x.shape[-1]
            idx = y_col.view(B, 1, 1, 1).expand(B, M, 1, d)
            hq = x[:, n_ctx:].gather(2, idx).squeeze(2)              # outcome cell of each query row
            y_logits = self.y_head(hq)                               # (B, M, n_bins)
        return edge_logits, y_logits

    # ---- bar distribution helpers
    def y_to_bin(self, y_std):
        lo, hi = -self.cfg.y_range, self.cfg.y_range
        width = (hi - lo) / self.cfg.n_bins
        return ((y_std.clamp(lo, hi - 1e-4) - lo) / width).long().clamp(0, self.cfg.n_bins - 1)

    def bin_mean(self, y_logits):
        return torch.softmax(y_logits.float(), -1) @ self.bin_centers


def prepare_inputs(ctx, qry, roles, feat_mask):
    """Standardise every column with context statistics, hide the outcome in query rows.
    ctx (B, N, F), qry (B, M, F) raw values -> vals, miss (B, N+M, F), y_col, y_mu, y_sd (B,)."""
    N = ctx.shape[1]
    mu = ctx.mean(1, keepdim=True)
    sd = ctx.std(1, keepdim=True).clamp_min(1e-4)
    vals = ((torch.cat([ctx, qry], 1) - mu) / sd).clamp(-10, 10)
    is_y = (roles == 2).float()                                     # (B, F)
    miss = torch.zeros_like(vals)
    miss[:, N:] = is_y[:, None, :]
    vals = vals * (1 - miss) * feat_mask[:, None, :].float()
    y_col = is_y.argmax(1)
    y_mu = mu[:, 0].gather(1, y_col[:, None]).squeeze(1)
    y_sd = sd[:, 0].gather(1, y_col[:, None]).squeeze(1)
    return vals, miss, y_col, y_mu, y_sd


def forward_batch(model, batch, gen=None):
    """Run the model on a prior batch (or any batch dict with ctx/qry/roles/feat_mask)."""
    vals, miss, y_col, y_mu, y_sd = prepare_inputs(batch["ctx"], batch["qry"], batch["roles"], batch["feat_mask"])
    dev = vals.device.type
    with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        edge_logits, y_logits = model(vals, miss, batch["roles"], batch["feat_mask"],
                                      batch["ctx"].shape[1], y_col, gen)
    return edge_logits.float(), (y_logits.float() if y_logits is not None else None), y_mu, y_sd


def compute_loss(model, batch, edge_weight=1.0, gen=None):
    edge_logits, y_logits, y_mu, y_sd = forward_batch(model, batch, gen)
    fm = batch["feat_mask"]
    Fn = fm.shape[1]
    eye = torch.eye(Fn, dtype=torch.bool, device=fm.device)
    pair = fm[:, :, None] & fm[:, None, :] & ~eye
    edge_loss = F.binary_cross_entropy_with_logits(edge_logits[pair], batch["adj"][pair])

    has = batch["has_effect"].float()
    y_std = (batch["y_qry"] - y_mu[:, None]) / y_sd[:, None]
    ce = F.cross_entropy(y_logits.reshape(-1, y_logits.shape[-1]), model.y_to_bin(y_std).reshape(-1),
                         reduction="none").view_as(y_std)
    eff_loss = (ce * has[:, None]).sum() / (has.sum() * ce.shape[1]).clamp_min(1)
    loss = eff_loss + edge_weight * edge_loss
    return loss, {"loss": loss.item(), "effect_nll": eff_loss.item(), "edge_bce": edge_loss.item()}, \
        (edge_logits, y_logits, y_mu, y_sd)
