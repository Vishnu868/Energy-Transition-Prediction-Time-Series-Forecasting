"""Trip classifier inference + SHAP explanations."""
import os

import numpy as np
import torch

import config
from nets.bilstm_attention import BiLSTMAttention
from services.feature_engineer import FEATURES, engineer

_CACHE = {}


def load(path=None):
    path = path or os.path.join(config.MODEL_DIR, "classifier.pt")
    if path not in _CACHE:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = BiLSTMAttention(n_features=len(ck["features"]))
        net.load_state_dict(ck["state_dict"])
        net.eval()
        _CACHE[path] = (net, ck)
    return _CACHE[path]


def feature_windows(df, p_max, warn_ratio, seq_len, n_last=1):
    F = engineer(df, p_max, warn_ratio).values
    if len(F) < seq_len:
        F = np.concatenate([np.repeat(F[:1], seq_len - len(F), axis=0), F])
    ends = np.arange(max(seq_len - 1, len(F) - n_last), len(F))
    idx = ends[:, None] + np.arange(-seq_len + 1, 1)[None, :]
    return F[idx].astype("float32")


def predict_proba(x, path=None):
    net, _ = load(path)
    with torch.no_grad():
        logits = net(torch.from_numpy(x))
        p = torch.softmax(logits, 1).numpy()
    return p, net.last_attention.numpy()


def classify(df, p_max, warn_ratio, path=None, n_history=240):
    net, ck = load(path)
    x = feature_windows(df, p_max, warn_ratio, ck["seq_len"], n_last=n_history)
    p, att = predict_proba(x, path)
    cur = p[-1]
    return {"probabilities": dict(zip(config.CLASSES, map(float, cur))),
            "predicted_class": config.CLASSES[int(np.argmax(cur))],
            "attention": att[-1].tolist(),
            "history_probabilities": {"trip": p[:, 2].tolist(), "warning": p[:, 1].tolist()}}, x


def explain(x_hist, path=None, n_background=100, target=None, seed=0):
    """SHAP values (GradientExplainer = expected gradients) for the latest window.

    Returns per-feature attribution summed over the time steps, for the predicted class.
    """
    import shap
    net, _ = load(path)
    rng = np.random.default_rng(seed)
    bg = x_hist[rng.choice(len(x_hist), min(n_background, len(x_hist)), replace=False)]
    target_x = torch.from_numpy(x_hist[-1:])
    explainer = shap.GradientExplainer(net, torch.from_numpy(bg))
    sv = explainer.shap_values(target_x, nsamples=200, rseed=seed)
    sv = np.asarray(sv)                       # (1, T, F, C) in recent shap versions
    if sv.ndim == 4:
        sv = sv[0]
    elif sv.ndim == 5:                         # list-of-classes layout -> (C, 1, T, F)
        sv = np.moveaxis(sv[:, 0], 0, -1)
    if target is None:
        with torch.no_grad():
            target = int(net(target_x).argmax(1))
    per_feature = sv[..., target].sum(axis=0)
    order = np.argsort(-np.abs(per_feature))
    return {"class": config.CLASSES[target],
            "features": [{"feature": FEATURES[i], "shap": float(per_feature[i])} for i in order]}
