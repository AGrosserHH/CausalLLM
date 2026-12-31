"""
Pretrain CausalFM on an endless stream of synthetic causal datasets (no download needed).

  # 2-minute pipeline test (runs on CPU too)
  python train.py --preset smoke --steps 300 --out runs/smoke
  # main run on the RTX 5090 (24 GB)
  python train.py --preset base --out runs/base
  # continue after an interruption
  python train.py --preset base --out runs/base --resume
"""
import argparse
import csv
import logging
import math
import os
import sys
import time

import numpy as np

# Variable batch shapes fragment the CUDA cache; on Windows the driver then spills reserved memory
# into shared system RAM (slow, and a source of illegal-memory-access crashes). Reclaim cached blocks early.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8")
import torch

from metrics import auroc
from model import CausalFM, ModelConfig, PRESETS, compute_loss
from prior import PriorConfig, sample_batch


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
    return a.lr * (a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def batch_size_for(n_rows, a, max_features):
    return int(max(1, min(a.max_batch, a.cell_budget // (n_rows * max_features))))


@torch.no_grad()
def validate(model, val_batches, edge_weight):
    model.eval()
    stats, scores, labels, ate_err = [], [], [], []
    gen = torch.Generator(device=val_batches[0]["ctx"].device).manual_seed(0)
    for b in val_batches:
        _, s, (edge_logits, y_logits, y_mu, y_sd) = compute_loss(model, b, edge_weight, gen)
        stats.append(s)
        fm = b["feat_mask"]
        eye = torch.eye(fm.shape[1], dtype=torch.bool, device=fm.device)
        pair = fm[:, :, None] & fm[:, None, :] & ~eye
        scores.append(edge_logits[pair].cpu().numpy())
        labels.append(b["adj"][pair].cpu().numpy())
        U = b["n_units"]
        y_hat = model.bin_mean(y_logits) * y_sd[:, None] + y_mu[:, None]
        tau_hat = y_hat[:, :U] - y_hat[:, U:]
        err = (tau_hat.mean(1) - b["tau"].mean(1)).abs()
        ate_err.append(err[b["has_effect"]].cpu().numpy())
    model.train()
    out = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
    out["edge_auroc"] = auroc(np.concatenate(scores), np.concatenate(labels))
    out["ate_abs_err"] = float(np.mean(np.concatenate(ate_err)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS.keys(), default="base")
    ap.add_argument("--out", default="runs/base")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--edge-weight", type=float, default=1.0, help="weight of the discovery loss")
    ap.add_argument("--min-ctx", type=int, default=64, help="observational rows per dataset (min)")
    ap.add_argument("--max-ctx", type=int, default=1024, help="observational rows per dataset (max)")
    ap.add_argument("--n-units", type=int, default=64, help="query units per dataset (x2 rows: do(1), do(0))")
    ap.add_argument("--cell-budget", type=int, default=120_000, help="table cells per step; lower if OOM")
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--grad-ckpt", action="store_true", help="less VRAM, ~30%% slower")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--mem-fraction", type=float, default=0.9,
                    help="hard cap on the CUDA allocator as a fraction of physical VRAM (0 disables)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.preset == "smoke":
        a.max_ctx, a.min_ctx, a.n_units = min(a.max_ctx, 128), min(a.min_ctx, 32), min(a.n_units, 16)
        a.warmup, a.eval_every, a.save_every = min(a.warmup, 50), min(a.eval_every, 100), min(a.save_every, 200)
        a.log_every = min(a.log_every, 20)

    os.makedirs(a.out, exist_ok=True)
    logger = logging.getLogger("causalfm")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(os.path.join(a.out, "train.log"), encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    current_step = "initialization"
    device = "cpu"

    def log_cuda_diagnostics():
        if device != "cuda":
            return
        try:
            index = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(index)
            logger.error(
                "CUDA diagnostics | device=%s | capability=%s | total_memory=%.2fGB | "
                "allocated=%.2fGB | reserved=%.2fGB | peak_allocated=%.2fGB | "
                "torch=%s | CUDA runtime=%s",
                props.name,
                f"{props.major}.{props.minor}",
                props.total_memory / 2**30,
                torch.cuda.memory_allocated(index) / 2**30,
                torch.cuda.memory_reserved(index) / 2**30,
                torch.cuda.max_memory_allocated(index) / 2**30,
                torch.__version__,
                torch.version.cuda or "unavailable",
            )
        except Exception as diagnostic_error:
            logger.warning("Could not collect CUDA diagnostics: %s", diagnostic_error)

    def log_uncaught_exception(exc_type, exc_value, exc_tb):
        if isinstance(exc_value, torch.cuda.OutOfMemoryError):
            logger.error(
                "CUDA out of memory at step %s; try a smaller --cell-budget or --max-batch, "
                "or enable --grad-ckpt.",
                current_step,
            )
        elif "cuda" in str(exc_value).lower():
            logger.error("CUDA-related failure reported at step %s", current_step)
        log_cuda_diagnostics()
        logger.error(
            "Unhandled exception at step %s",
            current_step,
            exc_info=(exc_type, exc_value, exc_tb),
        )
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = log_uncaught_exception

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    if device == "cuda" and 0 < a.mem_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    logger.info("Starting CausalFM training | preset=%s | steps=%d | device=%s",
                a.preset, a.steps, device)
    if device == "cuda":
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        logger.info("CUDA GPU: %s | capability %d.%d | total memory %.2fGB | PyTorch %s | CUDA runtime %s",
                    props.name, props.major, props.minor, props.total_memory / 2**30,
                    torch.__version__, torch.version.cuda or "unavailable")
    ckpt_path = os.path.join(a.out, "ckpt.pt")

    state = None
    if a.resume:
        candidates = [p for p in (ckpt_path, os.path.join(a.out, "ckpt.prev.pt")) if os.path.exists(p)]
        for path in candidates:
            try:
                state = torch.load(path, map_location="cpu", weights_only=False)
                break
            except Exception as e:
                logger.error("Could not read checkpoint %s (%s)", path, e)
        if candidates and state is None:
            raise SystemExit("All checkpoints are unreadable; refusing to restart from scratch.")
    if state:
        mcfg, pcfg = ModelConfig(**state["model_cfg"]), PriorConfig(**state["prior_cfg"])
        logger.info("Resuming from step %d", state["step"])
    else:
        mcfg = ModelConfig(**PRESETS[a.preset])
        pcfg = PriorConfig(max_features=mcfg.max_features)

    model = CausalFM(mcfg).to(device)
    model.grad_ckpt = a.grad_ckpt
    if state:
        model.load_state_dict(state["model"])
    logger.info("CausalFM %s: %.1fM params | device %s",
                a.preset, model.num_params() / 1e6, device)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.98), fused=device == "cuda")
    start = 0
    if state:
        if state.get("optimizer") is not None:
            opt.load_state_dict(state["optimizer"])
        else:
            logger.warning("Checkpoint has no optimizer state; AdamW moments restart from zero.")
        start = state["step"]
        del state

    # fixed validation datasets (same every evaluation)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        torch.manual_seed(12345)
        n_val = min(512, a.max_ctx)
        B_val = batch_size_for(n_val + 2 * a.n_units, a, pcfg.max_features)
        val_batches = [sample_batch(pcfg, B_val, n_val, a.n_units, device) for _ in range(8)]
    torch.manual_seed(a.seed + start)
    rng = np.random.default_rng(a.seed + start)

    log_f = open(os.path.join(a.out, "log.csv"), "a", newline="")
    log = csv.writer(log_f)
    if start == 0:
        log.writerow(["step", "loss", "effect_nll", "edge_bce", "val_effect_nll", "val_edge_bce",
                      "val_edge_auroc", "val_ate_abs_err", "lr", "datasets_per_s"])

    def save(step, name="ckpt.pt"):
        tmp = os.path.join(a.out, name + ".tmp")
        with open(tmp, "wb") as f:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                        "model_cfg": mcfg.to_dict(), "prior_cfg": pcfg.to_dict(), "args": vars(a)}, f)
            f.flush()
            os.fsync(f.fileno())
        final = os.path.join(a.out, name)
        if name == "ckpt.pt" and os.path.exists(final):
            os.replace(final, os.path.join(a.out, "ckpt.prev.pt"))
        os.replace(tmp, final)

    model.train()
    t0, s0, n_ds, run = time.time(), start, 0, {}
    for step in range(start, a.steps):
        current_step = step
        if step % a.eval_every == 0 or step == a.steps - 1:
            v = validate(model, val_batches, a.edge_weight)
            logger.info("[val] step %d | effect NLL %.3f | edge BCE %.3f | edge AUROC %.3f | "
                        "ATE abs err %.3f (outcome sd = 1)",
                        step, v["effect_nll"], v["edge_bce"], v["edge_auroc"], v["ate_abs_err"])
            log.writerow([step, "", "", "", f"{v['effect_nll']:.4f}", f"{v['edge_bce']:.4f}",
                          f"{v['edge_auroc']:.4f}", f"{v['ate_abs_err']:.4f}", "", ""])
            log_f.flush()
            t0, s0, n_ds = time.time(), step, 0
        if step > start and step % a.save_every == 0:
            save(step)

        n_ctx = int(rng.integers(a.min_ctx, a.max_ctx + 1))
        B = batch_size_for(n_ctx + 2 * a.n_units, a, pcfg.max_features)
        batch = sample_batch(pcfg, B, n_ctx, a.n_units, device)

        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr
        loss, s, _ = compute_loss(model, batch, a.edge_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()
        if not math.isfinite(s["loss"]):
            message = f"Non-finite loss at step {step}; lower --lr."
            logger.error(message)
            raise SystemExit(message)

        n_ds += B
        for k, val in s.items():
            run[k] = 0.98 * run.get(k, val) + 0.02 * val
        if step % a.log_every == 0:
            dt = max(time.time() - t0, 1e-9)
            eta_h = (a.steps - step - 1) * dt / (step - s0 + 1) / 3600
            mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            reserved = torch.cuda.memory_reserved() / 2**30 if device == "cuda" else 0.0
            logger.info("step %6d/%d | loss %.3f (effect %.3f, edges %.3f) | lr %.1e | "
                        "gnorm %.2f | %.0f datasets/s | peak allocated %.2fGB | reserved %.2fGB | ETA %.1fh",
                        step, a.steps, run["loss"], run["effect_nll"], run["edge_bce"],
                        lr, float(gnorm), n_ds / dt, mem, reserved, eta_h)
            log.writerow([step, f"{run['loss']:.4f}", f"{run['effect_nll']:.4f}", f"{run['edge_bce']:.4f}",
                          "", "", "", "", f"{lr:.2e}", f"{n_ds / dt:.1f}"])
            log_f.flush()

    save(a.steps)
    save(a.steps, "final.pt")
    log_f.close()
    logger.info("Done: %s", os.path.join(a.out, "final.pt"))


if __name__ == "__main__":
    main()
