"""Inference helpers: load a checkpoint and run discovery + effect estimation on a numpy table."""
import numpy as np
import torch

from model import CausalFM, ModelConfig, prepare_inputs

COVARIATE, TREATMENT, OUTCOME = 0, 1, 2


def load_model(ckpt, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = CausalFM(ModelConfig(**state["model_cfg"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.no_grad()
def predict(model, ctx, roles, qry=None, n_ensemble=8, max_ctx=1024, chunk=1024, seed=0):
    """
    ctx   (N, F) observational data (numbers; binary treatment as 0/1)
    roles (F,)   0 = covariate, 1 = treatment, 2 = outcome (at most one each; all 0 = discovery only)
    qry   (M, F) optional rows to predict E[y | do(t), x] for; their outcome column is ignored
    Returns edge_prob (F, F) with edge_prob[i, j] = P(i -> j), and y_mean (M,) or None.
    """
    dev = next(model.parameters()).device
    ctx = np.asarray(ctx, dtype=np.float32)
    N, Fn = ctx.shape
    if Fn > model.cfg.max_features:
        raise ValueError(f"{Fn} columns > model max_features {model.cfg.max_features}; select fewer columns")
    roles_t = torch.tensor(np.asarray(roles), dtype=torch.long, device=dev)[None]
    fm = torch.ones(1, Fn, dtype=torch.bool, device=dev)
    want_y = qry is not None and len(qry) > 0 and (roles_t == OUTCOME).any().item()
    if want_y:
        qry = np.asarray(qry, dtype=np.float32)
    rng = np.random.default_rng(seed)

    edge_sum = np.zeros((Fn, Fn))
    y_sum = np.zeros(len(qry)) if want_y else None
    for e in range(n_ensemble):
        rows = rng.choice(N, max_ctx, replace=False) if N > max_ctx else np.arange(N)
        c = torch.from_numpy(ctx[rows]).to(dev)[None]
        q_parts = [qry[i:i + chunk] for i in range(0, len(qry), chunk)] if want_y else [qry[:0] if qry is not None else np.zeros((0, Fn), np.float32)]
        for qi, qp in enumerate(q_parts):
            gen = torch.Generator(device=dev).manual_seed(seed * 1000 + e)    # same column embedding per member
            q = torch.from_numpy(np.asarray(qp, dtype=np.float32)).to(dev)[None]
            vals, miss, y_col, y_mu, y_sd = prepare_inputs(c, q, roles_t, fm)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                edge_logits, y_logits = model(vals, miss, roles_t, fm, c.shape[1], y_col, gen)
            if qi == 0:
                edge_sum += torch.sigmoid(edge_logits.float())[0].cpu().numpy()
            if want_y:
                y = model.bin_mean(y_logits.float())[0] * y_sd + y_mu
                start = qi * chunk
                y_sum[start:start + len(qp)] += y.cpu().numpy()
    edge_prob = edge_sum / n_ensemble
    np.fill_diagonal(edge_prob, 0.0)
    return edge_prob, (y_sum / n_ensemble if want_y else None)


def estimate_effects(model, X, t, y, **kw):
    """
    Convenience wrapper. X (N, k) covariates, t (N,) binary treatment, y (N,) outcome.
    Returns cate (N,), ate, edge_prob over columns [X..., T, Y].
    Use PRE-treatment covariates in X for a valid total effect (see README).
    """
    X = np.asarray(X, dtype=np.float32).reshape(len(t), -1)
    t = np.asarray(t, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    ctx = np.column_stack([X, t, y])
    roles = [COVARIATE] * X.shape[1] + [TREATMENT, OUTCOME]
    q1 = np.column_stack([X, np.ones_like(t), np.zeros_like(y)])
    q0 = np.column_stack([X, np.zeros_like(t), np.zeros_like(y)])
    edge_prob, yq = predict(model, ctx, roles, np.vstack([q1, q0]), **kw)
    cate = yq[:len(t)] - yq[len(t):]
    return cate, float(cate.mean()), edge_prob
