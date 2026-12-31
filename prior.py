"""
Synthetic causal prior: samples random structural causal models (SCMs) on the GPU.

For every dataset in a batch it returns
  ctx       (B, N, F)   observational rows (the "context" the model sees)
  qry       (B, 2U, F)  interventional rows for U units: first U under do(T=1), last U under do(T=0),
                        with the SAME exogenous noise per unit (so y1 - y0 is that unit's true effect)
  y_qry     (B, 2U)     outcome of each query row (target of the effect head; hidden from the model)
  tau       (B, U)      true individual treatment effect y1 - y0 per unit
  adj       (B, F, F)   ground-truth directed graph among OBSERVED variables (adj[i, j] = 1 means i -> j);
                        paths through hidden confounders/mediators are projected onto direct edges
  roles     (B, F)      0 = covariate, 1 = treatment, 2 = outcome, 3 = padding
  feat_mask (B, F)      True for real (non-padded) columns
  has_effect(B,)        False -> pure causal-discovery dataset (no treatment/outcome designated)

Design (in the spirit of TabPFN / Do-PFN / CausalFM priors):
  * random DAG with 3..max_features observed nodes (+ up to max_latent hidden nodes)
  * each node: x_j = f_j(parents) + sigma_j * eps_j, f_j a random 1-hidden-layer MLP with a random
    activation (identity = linear SCM), eps_j Gaussian / Laplace / uniform
  * every node is standardised with observational statistics (removes "varsortability" shortcuts);
    the same affine map is reused under intervention so do() effects keep their true size
  * some covariates are binarised; treatment is binary with random strength of confounding/overlap
"""
import math
from dataclasses import dataclass, asdict

import torch


@dataclass
class PriorConfig:
    max_features: int = 30        # observed variables per dataset, incl. treatment + outcome
    min_features: int = 3
    max_latent: int = 3           # hidden variables (confounders / mediators)
    p_latent: float = 0.3         # share of datasets with hidden variables
    p_effect_task: float = 0.85   # share of datasets with a designated treatment/outcome
    p_direct_effect: float = 0.7  # P(edge T -> Y); otherwise effect only via mediators or none
    min_exp_parents: float = 0.5  # expected number of parents per node, sampled per dataset
    max_exp_parents: float = 3.0
    hidden: int = 16              # hidden width of mechanism MLPs
    p_linear: float = 0.3         # share of linear mechanisms
    p_binary: float = 0.15        # share of binarised covariates
    min_noise: float = 0.1
    max_noise: float = 1.0

    def to_dict(self):
        return asdict(self)


N_ACTS = 6


def _activations(h):
    # identity, tanh, relu, sin, sigmoid, abs
    return torch.stack([h, torch.tanh(h), torch.relu(h), torch.sin(h), torch.sigmoid(h), h.abs()])


def _uniform(shape, lo, hi, device):
    return lo + (hi - lo) * torch.rand(shape, device=device)


@torch.no_grad()
def sample_batch(cfg: PriorConfig, B: int, n_ctx: int, n_units: int, device="cpu"):
    Fmax = cfg.max_features
    D = Fmax + cfg.max_latent
    H = cfg.hidden
    ar = torch.arange(D, device=device)
    bidx = torch.arange(B, device=device)

    # ---- sizes
    d_obs = torch.randint(cfg.min_features, Fmax + 1, (B,), device=device)
    if cfg.max_latent > 0:
        n_lat = torch.randint(1, cfg.max_latent + 1, (B,), device=device)
        n_lat = n_lat * (torch.rand(B, device=device) < cfg.p_latent).long()
    else:
        n_lat = torch.zeros(B, dtype=torch.long, device=device)
    d_tot = d_obs + n_lat
    valid = ar[None] < d_tot[:, None]                                         # (B, D)

    # ---- random DAG (node index = topological order)
    exp_par = _uniform((B,), cfg.min_exp_parents, cfg.max_exp_parents, device)
    p_edge = (2 * exp_par / (d_tot - 1).clamp_min(1).float()).clamp(max=1.0)
    upper = torch.ones(D, D, dtype=torch.bool, device=device).triu(1)
    A = (torch.rand(B, D, D, device=device) < p_edge[:, None, None]) & upper
    A &= valid[:, :, None] & valid[:, None, :]

    # treatment before outcome in topological order
    t_pos = (torch.rand(B, device=device) * (d_tot - 1).float()).long()            # 0 .. d_tot-2
    y_pos = t_pos + 1 + (torch.rand(B, device=device) * (d_tot - 1 - t_pos).float()).long()
    direct = torch.rand(B, device=device) < cfg.p_direct_effect
    A[bidx, t_pos, y_pos] |= direct
    is_T = ar[None] == t_pos[:, None]
    is_Y = ar[None] == y_pos[:, None]

    # hidden variables: n_lat random nodes that are neither treatment nor outcome
    score = torch.rand(B, D, device=device)
    score[~valid | is_T | is_Y] = 2.0
    rank = score.argsort(1).argsort(1)
    latent = rank < n_lat[:, None]
    observed = valid & ~latent

    # ---- mechanisms
    Af = A.float()
    npar = Af.sum(1)                                                          # parents per node (B, D)
    gain = _uniform((B, D), 0.5, 2.0, device)
    W1 = torch.randn(B, D, D, H, device=device) * (gain / npar.clamp_min(1).sqrt())[:, None, :, None]
    b1 = 0.5 * torch.randn(B, D, H, device=device)
    W2 = torch.randn(B, D, H, device=device) / math.sqrt(H)
    act = torch.randint(1, N_ACTS, (B, D), device=device)
    act[torch.rand(B, D, device=device) < cfg.p_linear] = 0
    act_1h = torch.nn.functional.one_hot(act, N_ACTS).float()                 # (B, D, K)
    sigma = torch.exp(_uniform((B, D), math.log(cfg.min_noise), math.log(cfg.max_noise), device))
    noise_type = torch.nn.functional.one_hot(torch.randint(0, 3, (B, D), device=device), 3).float()
    is_bin = (torch.rand(B, D, device=device) < cfg.p_binary) & ~is_T & ~is_Y
    thr = 0.5 * torch.randn(B, D, device=device)
    t_scale = _uniform((B,), 0.5, 3.0, device)                               # confounding strength
    t_bias = 0.5 * torch.randn(B, device=device)                              # treated share
    mu = torch.zeros(B, D, device=device)
    sd = torch.ones(B, D, device=device)

    def make_noise(R):
        g = torch.randn(B, R, D, device=device)
        u = (torch.rand(B, R, D, device=device) - 0.5) * math.sqrt(12.0)
        e1 = -torch.log(torch.rand(B, R, D, device=device).clamp_min(1e-12))
        e2 = -torch.log(torch.rand(B, R, D, device=device).clamp_min(1e-12))
        lap = (e1 - e2) / math.sqrt(2.0)
        nt = noise_type[:, None]                                              # (B, 1, D, 3)
        eps = g * nt[..., 0] + lap * nt[..., 1] + u * nt[..., 2]
        u_t = torch.rand(B, R, device=device)                                 # treatment-assignment noise
        return eps, u_t

    n_steps = int(d_tot.max())

    def run(eps, u_t, t_value=None, fit_stats=False):
        R = eps.shape[1]
        X = torch.zeros(B, R, D, device=device)
        for j in range(n_steps):
            par = Af[:, :, j]                                                 # (B, D)
            h = torch.einsum("brd,bdh->brh", X * par[:, None, :], W1[:, :, j]) + b1[:, j][:, None, :]
            h = (_activations(h) * act_1h[:, j].T[:, :, None, None]).sum(0)
            f = torch.einsum("brh,bh->br", h, W2[:, j])
            f = f * (par.sum(1) > 0).float()[:, None]                         # root nodes: noise only
            v = f + sigma[:, j, None] * eps[:, :, j]
            if fit_stats:
                mu[:, j] = v.mean(1)
                sd[:, j] = v.std(1).clamp_min(1e-6)
            v = (v - mu[:, j, None]) / sd[:, j, None]
            v = torch.where(is_bin[:, j, None], (v > thr[:, j, None]).float(), v)
            t_obs = (u_t < torch.sigmoid(v * t_scale[:, None] + t_bias[:, None])).float()
            if t_value is None:
                v = torch.where(is_T[:, j, None], t_obs, v)
            else:
                v = torch.where(is_T[:, j, None], torch.full_like(v, t_value), v)
            X[:, :, j] = v * valid[:, j, None].float()
        return X

    eps, u_t = make_noise(n_ctx)
    X_obs = run(eps, u_t, fit_stats=True)
    eps_q, u_q = make_noise(n_units)
    X1 = run(eps_q, u_q, t_value=1.0)
    X0 = run(eps_q, u_q, t_value=0.0)
    y1, y0 = X1[bidx, :, y_pos], X0[bidx, :, y_pos]                           # (B, U)
    X_q = torch.cat([X1, X0], 1)
    y_qry = torch.cat([y1, y0], 1)

    # ---- project hidden nodes out of the graph: i -> (hidden ...) -> j becomes i -> j
    L = latent.float()
    A_LL = Af * L[:, :, None] * L[:, None, :]
    P = Af * L[:, None, :]
    for _ in range(cfg.max_latent):
        P = (P + P @ A_LL).clamp(max=1.0)
    A_proj = (Af + P @ Af).clamp(max=1.0)

    # ---- keep observed columns, shuffle their order
    score = torch.rand(B, D, device=device)
    score[~observed] = 2.0
    perm = score.argsort(1)[:, :Fmax]                                         # observed first, random order

    def cols(X):
        return X.gather(2, perm[:, None, :].expand(B, X.shape[1], Fmax))

    ctx, qry = cols(X_obs), cols(X_q)
    adj = A_proj.gather(1, perm[:, :, None].expand(B, Fmax, D)).gather(2, perm[:, None, :].expand(B, Fmax, Fmax))
    has_effect = torch.rand(B, device=device) < cfg.p_effect_task
    roles_full = torch.zeros(B, D, dtype=torch.long, device=device)
    roles_full[is_T] = 1
    roles_full[is_Y] = 2
    roles_full = torch.where(has_effect[:, None], roles_full, torch.zeros_like(roles_full))
    roles = roles_full.gather(1, perm)
    feat_mask = torch.arange(Fmax, device=device)[None] < d_obs[:, None]
    roles[~feat_mask] = 3
    fm = feat_mask.float()
    ctx, qry = ctx * fm[:, None], qry * fm[:, None]
    adj = adj * fm[:, :, None] * fm[:, None, :]

    Fb = int(d_obs.max())                                                     # trim padding to batch max
    return {
        "ctx": ctx[..., :Fb], "qry": qry[..., :Fb], "y_qry": y_qry, "tau": y1 - y0,
        "adj": adj[:, :Fb, :Fb], "roles": roles[:, :Fb], "feat_mask": feat_mask[:, :Fb],
        "has_effect": has_effect, "n_units": n_units,
    }


if __name__ == "__main__":
    b = sample_batch(PriorConfig(), B=4, n_ctx=200, n_units=16)
    for k, v in b.items():
        print(k, tuple(v.shape) if torch.is_tensor(v) else v)
    print("roles[0]:", b["roles"][0].tolist())
    print("edges[0]:", int(b["adj"][0].sum()), "| true ATE per dataset:", b["tau"].mean(1).tolist())
