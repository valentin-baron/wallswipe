#!/usr/bin/env python3
"""wallswipe's taste model: CLIP image embeddings plus a classifier trained on your swipes.

Runs as a child process of wallswipe.py inside its own venv (it needs torch and
open_clip_torch, wallswipe itself stays stdlib-only). Speaks JSON lines on stdin/stdout,
one request -> one response:

  {"op": "missing", "keys": [...]} -> {"missing": [keys without an embedding yet]}
  {"op": "embed", "items": [{"key": "wallhaven:abc", "path": "/cached/thumb"}]}
      -> {"ok": ["wallhaven:abc"], "failed": [...]}   (already-known keys are skipped)
  {"op": "train", "labels": {"wallhaven:abc": 1, ...}}
      -> {"trained": true, "n": .., "yes": .., "acc": .., "auc": .., "c": ..}
  {"op": "score", "keys": [...]}  -> {"scores": {"wallhaven:abc": 0.81, ...}}
  {"op": "save", "keys": [...]}   -> persists those keys' embeddings to disk

The CLIP model itself is frozen; only a logistic regression on top of the embedding is
trained, so retraining after every swipe takes milliseconds.
"""

import json
import os
import sys
from pathlib import Path

# Protocol goes to the real stdout; anything libraries print goes to stderr.
proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)

import numpy as np  # noqa: E402
import open_clip  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

MODEL, PRETRAINED = "ViT-L-14-quickgelu", "openai"
STATE_DIR = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "wallswipe"
EMB_FILE = STATE_DIR / "embeddings.npz"
BATCH = 32
C_GRID = (0.3, 1.0, 3.0, 10.0, 30.0)  # inverse L2 strength, picked by cross-validation
FOLDS = 5

device = "cuda" if torch.cuda.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
model = model.to(device).eval()
if device == "cuda":
    model = model.half()

emb = {}  # key -> unit-length float32 vector
try:
    z = np.load(EMB_FILE)
    if str(z["model"]) == f"{MODEL}/{PRETRAINED}":
        emb = dict(zip(z["keys"].tolist(), z["vecs"]))
except (OSError, KeyError, ValueError):
    pass
clf = None  # (w, b) once trained


@torch.no_grad()
def embed(items):
    ok, failed = [], []
    todo = []
    for it in items:
        if it["key"] in emb:
            ok.append(it["key"])
            continue
        try:
            with Image.open(it["path"]) as im:
                todo.append((it["key"], preprocess(im.convert("RGB"))))
        except Exception as e:
            print(f"taste_model: cannot read {it['path']}: {e}", file=sys.stderr, flush=True)
            failed.append(it["key"])
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        x = torch.stack([t for _, t in chunk]).to(device)
        if device == "cuda":
            x = x.half()
        v = model.encode_image(x).float()
        v = (v / v.norm(dim=-1, keepdim=True)).cpu().numpy()
        for (k, _), vec in zip(chunk, v):
            emb[k] = vec
            ok.append(k)
    return {"ok": ok, "failed": failed}


def fit(x, y, c):
    """Class-balanced L2 logistic regression; returns (w, b)."""
    x = torch.from_numpy(x)
    y = torch.from_numpy(y).float()
    pos = y.sum().clamp(min=1)
    neg = (len(y) - y.sum()).clamp(min=1)
    sw = torch.where(y > 0, len(y) / (2 * pos), len(y) / (2 * neg))
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logit = x @ w + b
        loss = (sw * torch.nn.functional.binary_cross_entropy_with_logits(
            logit, y, reduction="none")).mean() + (w @ w) / (2 * c * len(y))
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def predict(model_, x):
    w, b = model_
    return 1 / (1 + np.exp(-(x @ w + b)))


def auc(y, p):
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def train(labels):
    global clf
    keys = [k for k in labels if k in emb]
    y = np.array([labels[k] for k in keys], dtype=np.int64)
    if len(keys) < 20 or y.sum() < 5 or (1 - y).sum() < 5:
        clf = None
        return {"trained": False, "n": len(keys), "yes": int(y.sum())}
    x = np.stack([emb[k] for k in keys]).astype(np.float32)
    rng = np.random.default_rng(0)
    # Stratified folds so every fold sees both verdicts.
    fold = np.empty(len(y), dtype=np.int64)
    for cls in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == cls))
        fold[idx] = np.arange(len(idx)) % FOLDS
    best = None
    for c in C_GRID:
        p = np.empty(len(y))
        for f in range(FOLDS):
            tr = fold != f
            p[~tr] = predict(fit(x[tr], y[tr], c), x[~tr])
        # Balanced accuracy: the model is class-balanced, so 0.5 is its yes/no line.
        acc = float(((p >= 0.5) == y)[y == 1].mean() / 2 + ((p >= 0.5) == y)[y == 0].mean() / 2)
        score = (auc(y, p), acc, c)
        if best is None or score[0] > best[0]:
            best = score
    clf = fit(x, y, best[2])
    return {"trained": True, "n": len(keys), "yes": int(y.sum()), "auc": best[0],
            "acc": best[1], "c": best[2]}


def missing(keys):
    return {"missing": [k for k in keys if k not in emb]}


def score(keys):
    if clf is None:
        return {"scores": {}}
    have = [k for k in keys if k in emb]
    if not have:
        return {"scores": {}}
    p = predict(clf, np.stack([emb[k] for k in have]))
    return {"scores": {k: round(float(v), 4) for k, v in zip(have, p)}}


def save(keys):
    keep = [k for k in keys if k in emb]
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = EMB_FILE.with_name("embeddings.tmp.npz")
    np.savez(tmp, model=f"{MODEL}/{PRETRAINED}", keys=np.array(keep, dtype=object).astype(str),
             vecs=np.stack([emb[k] for k in keep]) if keep else np.zeros((0, 1), np.float32))
    tmp.replace(EMB_FILE)
    return {"saved": len(keep)}


OPS = {"missing": lambda r: missing(r["keys"]), "embed": lambda r: embed(r["items"]), "train": lambda r: train(r["labels"]),
       "score": lambda r: score(r["keys"]), "save": lambda r: save(r["keys"])}

print(json.dumps({"ready": True, "device": device, "model": f"{MODEL}/{PRETRAINED}",
                  "known": len(emb)}), file=proto, flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
        out = OPS[req["op"]](req)
    except Exception as e:  # a bad request must not kill the model
        out = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(out), file=proto, flush=True)
