"""Metrics for causal discovery (graphs) and effect estimation."""
import numpy as np


def auroc(scores, labels):
    """Area under the ROC curve via the rank-sum (Mann-Whitney) formula."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).ravel().astype(bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = s.argsort(kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def to_graph(prob, threshold=0.5):
    """Edge-probability matrix -> 0/1 DAG-ish adjacency: keep i->j if p > threshold and p(i->j) >= p(j->i)."""
    p = np.asarray(prob, dtype=np.float64).copy()
    np.fill_diagonal(p, 0)
    return ((p > threshold) & (p >= p.T)).astype(int)


def top_k_graph(prob, k):
    p = np.asarray(prob, dtype=np.float64).copy()
    np.fill_diagonal(p, -1)
    p = np.where(p >= p.T, p, -1)            # one direction per pair
    g = np.zeros_like(p, dtype=int)
    if k > 0:
        idx = np.argsort(p, axis=None)[::-1][:k]
        g.flat[idx] = 1
    return g


def shd(pred, true):
    """Structural Hamming distance: missing, extra and reversed edges each count 1."""
    p, t = np.asarray(pred).astype(bool), np.asarray(true).astype(bool)
    diff = (p != t) | (p.T != t.T)
    return int(np.triu(diff, 1).sum())


def directed_f1(pred, true):
    p, t = np.asarray(pred).astype(bool), np.asarray(true).astype(bool)
    tp = (p & t).sum()
    prec = tp / max(p.sum(), 1)
    rec = tp / max(t.sum(), 1)
    return float(2 * prec * rec / max(prec + rec, 1e-12)), float(prec), float(rec)


def pehe(tau_hat, tau):
    """Precision in estimating heterogeneous effects: RMSE of individual effects."""
    return float(np.sqrt(np.mean((np.asarray(tau_hat) - np.asarray(tau)) ** 2)))


def ols_t_learner(x_ctx, t_ctx, y_ctx, x1, x0, ridge=1e-3):
    """Baseline: separate (ridge) linear regressions for treated and control; returns CATE for paired units."""
    def fit(x, y):
        Xd = np.column_stack([np.ones(len(x)), x])
        w = np.linalg.solve(Xd.T @ Xd + ridge * np.eye(Xd.shape[1]), Xd.T @ y)
        return lambda z: np.column_stack([np.ones(len(z)), z]) @ w
    m1, m0 = t_ctx > 0.5, t_ctx <= 0.5
    if m1.sum() < 2 or m0.sum() < 2:
        return np.zeros(len(x1))
    return fit(x_ctx[m1], y_ctx[m1])(x1) - fit(x_ctx[m0], y_ctx[m0])(x0)


def diff_in_means(t, y):
    t = np.asarray(t) > 0.5
    if t.all() or (~t).all():
        return 0.0
    return float(np.mean(y[t]) - np.mean(y[~t]))
