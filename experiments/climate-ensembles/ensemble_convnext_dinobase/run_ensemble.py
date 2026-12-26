import math
import numpy as np
import torch
import torch.nn.functional as F

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    n_cls = len(classes)
    cm = np.bincount(y_true * n_cls + y_pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = np.diag(cm).astype(float)
    row_sum = cm.sum(axis=1).astype(float)
    col_sum = cm.sum(axis=0).astype(float)
    recall = np.divide(tp, row_sum, out=np.zeros_like(tp), where=row_sum > 0)
    precision = np.divide(tp, col_sum, out=np.zeros_like(tp), where=col_sum > 0)
    f1 = np.divide(2 * tp, row_sum + col_sum, out=np.zeros_like(tp), where=(row_sum + col_sum) > 0)
    return {
        "n": int(len(y_true)),
        "correct": int(tp.sum()),
        "accuracy": float(tp.sum() / len(y_true)),
        "macro_f1": float(f1.mean()),
        "recall": recall.tolist(),
        "precision": precision.tolist(),
        "f1": f1.tolist(),
        "matrix": cm.tolist(),
    }


def mcnemar_exact_p(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    # Exact two-sided binomial p-value for p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def paired_stats(y_true: np.ndarray, pred_ref: np.ndarray, pred_new: np.ndarray, seq_idx: np.ndarray) -> dict:
    a = (pred_ref == y_true)
    b = (pred_new == y_true)
    d = b.astype(int) - a.astype(int)
    n01 = int((~a & b).sum())  # wrong -> right
    n10 = int((a & ~b).sum())  # right -> wrong
    c = np.bincount(seq_idx)
    w = np.bincount(seq_idx, weights=d)
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(20):
        idx = rng.integers(len(c), size=(500, len(c)))
        samples.append(100.0 * w[idx].sum(axis=1) / c[idx].sum(axis=1))
    lo, hi = np.percentile(np.concatenate(samples), [2.5, 97.5])
    return {
        "wrong_to_right": n01,
        "right_to_wrong": n10,
        "net": int(d.sum()),
        "diff_pp": float(100.0 * d.mean()),
        "ci95_pp": [float(lo), float(hi)],
        "mcnemar_p": mcnemar_exact_p(n01, n10),
    }


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    logits = logits.detach().clone().float()
    labels = labels.detach().clone().long()
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.2, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        t = torch.exp(log_t)
        loss = F.cross_entropy(logits / t, labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).item())


def tune_alpha(scores_c: torch.Tensor, scores_d: torch.Tensor, y_val: torch.Tensor, is_prob: bool) -> tuple[float, float, float]:
    y_np = y_val.numpy()
    best_key = (-1.0, -1.0, -1e9)
    best_alpha = 0.5
    for step in range(0, 101):
        alpha = step / 100.0
        blend = alpha * scores_c + (1.0 - alpha) * scores_d
        pred = blend.argmax(dim=1).numpy()
        acc = float((pred == y_np).mean())
        m = compute_metrics(y_np, pred, list(range(5)))
        if is_prob:
            nll = float(-torch.log(blend.clamp_min(1e-12))[torch.arange(len(y_val)), y_val].mean().item())
        else:
            nll = float(F.cross_entropy(blend, y_val).item())
        key = (acc, m["macro_f1"], -nll)
        if key > best_key:
            best_key = key
            best_alpha = alpha
    return best_alpha, best_key[0], best_key[1]
