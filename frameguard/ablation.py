"""Temporal ablation on cached CNN features: window length and recurrent cell type.

Every variant trains a fresh recurrent head (128 hidden units, last step to one logit) on the same cached features,
splits, sampler and epoch budget as the deployed LSTM. The epoch is chosen on validation ROC-AUC, the decision
threshold on validation videos, and test metrics are reported on the videos every variant can score, so the
comparison is like for like. The deployed model is not changed.
"""

from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .data import read_index
from .evaluate import assign_domains
from .metrics import classification_metrics, select_threshold
from .model import load_checkpoint
from .temporal import STRIDE, window_starts


class Head(nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.rnn = (nn.LSTM if cell == "lstm" else nn.GRU)(1280, 128, batch_first=True)
        self.out = nn.Linear(128, 1)

    def forward(self, x):
        return self.out(self.rnn(x)[0][:, -1]).squeeze(-1)


def _load(folder, rows):
    """All cached features in one float16 array plus, per video, the frame offsets of each track."""
    features, videos, offset = [], [], 0
    for row in rows:
        with np.load(Path(folder) / row["file"], allow_pickle=False) as data:
            values, timestamps, tracks = data["features"].astype(np.float16), data["timestamps"], data["tracks"]
        tracks_idx = [(timestamps[idx], idx + offset) for track in np.unique(tracks) for idx in [np.flatnonzero(tracks == track)]]
        features.append(values); videos.append(tracks_idx); offset += len(values)
    return np.concatenate(features), videos


def _windows(videos, window):
    """(video index, frame indices) for every continuous window of this length."""
    return [(v, idx[s:s + window]) for v, tracks in enumerate(videos) for times, idx in tracks
            for s in window_starts(times, window=window, stride=STRIDE)]


def _video_scores(model, store, windows, device, batch=512):
    model.eval()
    scores = {}
    with torch.inference_mode():
        for i in range(0, len(windows), batch):
            chunk = windows[i:i + batch]
            x = store[torch.as_tensor(np.stack([w for _, w in chunk]), device=device)].float()
            for (v, _), p in zip(chunk, torch.sigmoid(model(x)).tolist()):
                scores.setdefault(v, []).append(p)
    return {v: float(np.mean(s)) for v, s in scores.items()}


def ablate_temporal(folder, checkpoint, output, device="cpu", windows=(8, 16, 32), cells=("lstm", "gru"),
                    seeds=(0, 1, 2), epochs=5, batch_size=64):
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new report path to preserve previous results")
    _, metadata = load_checkpoint(checkpoint, "cpu")
    index = read_index(folder, "features")
    rows = {split: [r for r in index["videos"] if r["split"] == split] for split in ("train", "val", "test")}
    data = {split: _load(folder, split_rows) for split, split_rows in rows.items()}
    stores = {split: torch.from_numpy(values).to(device) for split, (values, _) in data.items()}
    probes = assign_domains([{k: r[k] for k in ("dataset", "video_id", "label")} for r in rows["test"]], metadata["training_groups"])
    per_split = {(split, w): _windows(data[split][1], w) for split in rows for w in windows}
    common = set.intersection(*({v for v, _ in per_split[("test", w)]} for w in windows))  # test videos every variant scores
    # Unseen-method fakes count only towards the unseen group (real videos count towards both), as in evaluate().
    trained = {v for v, p in enumerate(probes) if any("unseen" not in d for d in p["domains"])}
    unseen_domain = next((d for p in probes for d in p["domains"] if "unseen" in d), None)
    draws = len(per_split[("train", 16 if 16 in windows else windows[0])])  # same epoch length for every variant
    variants = []
    for cell in cells:
        for window in windows:
            train_windows = per_split[("train", window)]
            bucket = lambda v: (rows["train"][v]["dataset"], rows["train"][v]["label"])
            per_video, buckets = Counter(v for v, _ in train_windows), Counter(bucket(v) for v in {v for v, _ in train_windows})
            weights = torch.tensor([1 / (per_video[v] * buckets[bucket(v)]) for v, _ in train_windows], dtype=torch.double)
            labels = torch.tensor([rows["train"][v]["label"] for v, _ in train_windows], dtype=torch.float32, device=device)
            frames = np.stack([w for _, w in train_windows])
            runs = []
            for seed in seeds:
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                model = Head(cell).to(device)
                optimizer, loss_fn = torch.optim.AdamW(model.parameters(), lr=1e-3), nn.BCEWithLogitsLoss()
                best = (-1.0, None, None)
                for epoch in range(epochs):
                    model.train()
                    order = torch.multinomial(weights, draws, replacement=True).numpy()
                    for i in range(0, draws, batch_size):
                        pick = order[i:i + batch_size]
                        x = stores["train"][torch.as_tensor(frames[pick], device=device)].float()
                        loss = loss_fn(model(x), labels[torch.as_tensor(pick, device=device)])
                        optimizer.zero_grad(set_to_none=True); loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
                    val = _video_scores(model, stores["val"], per_split[("val", window)], device)
                    y, s = [rows["val"][v]["label"] for v in val], list(val.values())
                    auc = classification_metrics(y, s, 0.5)["roc_auc"]
                    if auc > best[0]:
                        best = (auc, select_threshold(y, s), {k: v.detach().clone() for k, v in model.state_dict().items()})
                model.load_state_dict(best[2])
                test = _video_scores(model, stores["test"], per_split[("test", window)], device)
                result = {"seed": seed, "val_auc": best[0], "threshold": best[1]}
                for name, keep in (("all", lambda v: v in trained), ("common", lambda v: v in trained and v in common),
                                   ("unseen", lambda v: unseen_domain is not None and unseen_domain in probes[v]["domains"])):
                    chosen = [v for v in test if keep(v)]
                    y = [probes[v]["label"] for v in chosen]
                    if len(set(y)) == 2:
                        result[name] = {**classification_metrics(y, [test[v] for v in chosen], best[1]), "videos": len(chosen)}
                runs.append(result)
                print(f"Ablation {cell.upper()} window {window} seed {seed}: val AUC {best[0]:.4f}, "
                      f"test AUC {result.get('common', {}).get('roc_auc', float('nan')):.4f} (common videos)", flush=True)
            summary = lambda key, metric: [float(np.mean([r[key][metric] for r in runs if key in r])),
                                           float(np.std([r[key][metric] for r in runs if key in r]))] if all(key in r for r in runs) else None
            variants.append({"cell": cell, "window": window, "seconds": window / 8, "runs": runs,
                             "val_auc": [float(np.mean([r["val_auc"] for r in runs])), float(np.std([r["val_auc"] for r in runs]))],
                             "test_auc_common": summary("common", "roc_auc"), "test_f1_common": summary("common", "f1"),
                             "test_auc_all": summary("all", "roc_auc"), "unseen_auc": summary("unseen", "roc_auc"),
                             "train_windows": len(train_windows)})
    chosen = max(variants, key=lambda v: v["val_auc"][0])
    report = {"selected_on": "validation ROC-AUC (mean over seeds)", "selected": {"cell": chosen["cell"], "window": chosen["window"]},
              "deployed": {"cell": "lstm", "window": 16}, "seeds": list(seeds), "epochs": epochs,
              "common_test_videos": len(common), "variants": variants,
              "note": "Test numbers are reported for every variant but were not used to choose one."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
