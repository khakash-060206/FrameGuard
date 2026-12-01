"""Compare spatial averaging and temporal predictions on identical windows."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import Samples, read_index
from .media import normalise
from .metrics import classification_metrics, select_threshold, diagnostic_curves
from .model import load_checkpoint
from .temporal import window_starts
from .train import autocast, use_amp, video_predictions


def spatial_window_predictions(dataset):
    grouped = {}
    for video, selected in dataset.samples:
        grouped.setdefault(video, []).append(selected)
    result = []
    for video, windows in grouped.items():
        row = dataset.videos[video]
        with np.load(dataset.folder / row["file"], allow_pickle=False) as data:
            scores = torch.from_numpy(data["spatial_logits"]).sigmoid().numpy()
            score = float(np.mean([scores[indices].mean() for indices in windows]))
        result.append({"dataset": row["dataset"], "video_id": row["video_id"], "label": row["label"], "score": score})
    return result


FFPP = "FaceForensics++"


def assign_domains(predictions, training_groups):
    """Tag each prediction with the result groups it counts towards.

    Each dataset; "All datasets" when several are present; and, when FF++ has several manipulation
    methods, one group per method (that method's fakes plus all FF++ real videos). Fakes from a method
    absent from training/validation count only towards their "(unseen method)" group, never the totals.
    """
    trained = {row["video_id"].split("/")[0] for row in training_groups if row["dataset"] == FFPP}
    method = lambda p: p["video_id"].split("/")[0]
    methods = sorted({method(p) for p in predictions if p["dataset"] == FFPP and p["label"] == 1})
    name = lambda m: f"FF++ {m}" + ("" if m in trained else " (unseen method)")
    several = len({p["dataset"] for p in predictions}) > 1
    for p in predictions:
        ffpp_method = method(p) if p["dataset"] == FFPP else None
        unseen = p["label"] == 1 and ffpp_method is not None and ffpp_method not in trained
        domains = [] if unseen else [p["dataset"]] + (["All datasets"] if several else [])
        if ffpp_method and len(methods) > 1:
            domains += [name(m) for m in methods] if p["label"] == 0 else [name(ffpp_method)]
        p["domains"] = domains
    return predictions


def evaluate(folder, checkpoint, output, split="test", device="cpu", batch_size=8):
    if split not in {"test", "external"}:
        raise ValueError("Final evaluation accepts test or external only")
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new report path to preserve previous evaluation")
    model, metadata = load_checkpoint(checkpoint, device)
    if metadata["stage"] != "temporal":
        raise ValueError("Paired evaluation requires a trained temporal checkpoint")
    dataset = Samples(folder, split, temporal=True)
    if metadata["spatial_checkpoint_sha256"] != dataset.index["checkpoint_sha256"]:
        raise ValueError("Evaluation cache uses a different spatial backbone")
    def validation_groups(rows):
        return sorted((row["dataset"], row["video_id"], row["source_ids"], row["identity_ids"])
                      for row in rows if row["split"] == "val")
    if validation_groups(metadata["training_groups"]) != validation_groups(dataset.index["videos"]):
        raise ValueError("Use the original validation cohort for baseline threshold selection")
    used_groups = set()
    for row in metadata["training_groups"]:
        for field in ("source_ids", "identity_ids"):
            used_groups.update((row["dataset"], field, value) for value in row[field].split("|") if value)
    for row in dataset.videos:
        for field in ("source_ids", "identity_ids"):
            if any((row["dataset"], field, value) in used_groups for value in row[field].split("|") if value):
                raise ValueError(f"Evaluation overlaps training/validation: {row['video_id']}")
    # Spatial averaging over windows differs from averaging every frame; tune its threshold on validation windows only.
    validation = Samples(folder, "val", temporal=True)
    spatial_val = spatial_window_predictions(validation)
    spatial_threshold = select_threshold([p["label"] for p in spatial_val], [p["score"] for p in spatial_val])
    spatial = spatial_window_predictions(dataset)
    temporal, temporal_loss = video_predictions(model, dataset, batch_size, device)
    metrics, curves = {}, {}
    for name, predictions, threshold in (("spatial", spatial, spatial_threshold),
                                          ("temporal", temporal, metadata["threshold_temporal"])):
        metrics[name] = {}
        curves[name] = {}
        assign_domains(predictions, metadata["training_groups"])
        for domain in sorted({d for p in predictions for d in p["domains"]}):
            selected = [p for p in predictions if domain in p["domains"]]
            if len({p["label"] for p in selected}) < 2:
                continue  # ROC-AUC needs both classes
            metrics[name][domain] = classification_metrics([p["label"] for p in selected], [p["score"] for p in selected], threshold)
            curves[name][domain] = diagnostic_curves([p["label"] for p in selected], [p["score"] for p in selected])
    eligible = {p["video_id"] + "@" + p["dataset"] for p in temporal}
    excluded = [{"dataset": row["dataset"], "video_id": row["video_id"], "reason": "No continuous temporal window"}
                for row in dataset.videos if row["video_id"] + "@" + row["dataset"] not in eligible]
    excluded += [row for row in dataset.index["rejected"] if row["split"] == split]
    image = image_level(folder, dataset.index["videos"], metadata, split)
    report = {"split": split, "unit": "video", "calibrated": False, "metrics": metrics, "curves": curves, "image_level": image,
              "temporal_window_loss": temporal_loss,
              "spatial_predictions": spatial, "temporal_predictions": temporal, "unassessed": excluded,
              "manifest_sha256": dataset.index["manifest_sha256"], "checkpoint": str(checkpoint),
              "note": "Only identical continuous windows are compared. This does not include an external detector."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def _frame_scores(folder, rows):
    result = []
    for row in rows:
        with np.load(Path(folder) / row["file"], allow_pickle=False) as data:
            scores = 1 / (1 + np.exp(-data["spatial_logits"].astype(np.float64)))
        result.append({"dataset": row["dataset"], "video_id": row["video_id"], "label": row["label"], "scores": scores})
    return result


def _flatten(videos):
    return (np.concatenate([np.full(len(v["scores"]), v["label"]) for v in videos]),
            np.concatenate([v["scores"] for v in videos]))


def image_level(folder, rows, metadata, split, resamples=200, seed=7):
    """Every cached face crop scored on its own, as a single image would be (CNN only, no LSTM).

    Two thresholds: the one the site applies to images (chosen on validation video averages) and one chosen on
    validation frames. Crops from one video are correlated, so the ROC-AUC interval resamples whole videos.
    """
    validation = _frame_scores(folder, [r for r in rows if r["split"] == "val"])
    labels, scores = _flatten(validation)
    frame_threshold = select_threshold(labels.tolist(), scores.tolist())
    test = assign_domains(_frame_scores(folder, [r for r in rows if r["split"] == split]), metadata["training_groups"])
    rng, metrics = np.random.default_rng(seed), {}
    for domain in sorted({d for v in test for d in v["domains"]}):
        videos = [v for v in test if domain in v["domains"]]
        y, s = _flatten(videos)
        if len(set(y.tolist())) < 2:
            continue
        aucs = []
        for _ in range(resamples):
            yy, ss = _flatten([videos[i] for i in rng.integers(0, len(videos), len(videos))])
            if len(set(yy.tolist())) == 2:
                aucs.append(roc_auc_score(yy, ss))
        metrics[domain] = {"frames": int(len(y)), "videos": len(videos),
                           "auc_ci": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))] if aucs else None,
                           "site_threshold": classification_metrics(y.tolist(), s.tolist(), metadata["threshold_spatial"]),
                           "frame_threshold": classification_metrics(y.tolist(), s.tolist(), frame_threshold)}
    return {"unit": "face crop", "threshold_site": metadata["threshold_spatial"], "threshold_frames": frame_threshold,
            "metrics": metrics,
            "note": "Each video's sampled face crops scored separately by the CNN; every prepared test video counts."}


ROBUSTNESS_CONDITIONS = (("Original", "none", None), ("JPEG quality 75", "jpeg", 75), ("JPEG quality 50", "jpeg", 50),
                         ("JPEG quality 30", "jpeg", 30), ("JPEG quality 15", "jpeg", 15),
                         ("Downscaled to 1/2", "scale", 0.5), ("Downscaled to 1/3", "scale", 1 / 3),
                         ("Downscaled to 1/4", "scale", 0.25))


def degrade(crop, kind, level):
    """Quality loss applied to an RGB 224 x 224 face crop: JPEG re-compression, or downscale then upscale back."""
    if kind == "jpeg":
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if kind == "scale":
        size = crop.shape[0]
        small = cv2.resize(crop, (max(8, round(size * level)),) * 2, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(crop)


def robustness(folder, checkpoint, output, split="test", device="cpu", max_frames=32, amp=None):
    """Re-score test videos after each quality loss in ROBUSTNESS_CONDITIONS, at the checkpoint's own thresholds.

    The first max_frames crops of each video are degraded, encoded by the CNN, and scored per frame (CNN) and per
    16-frame window (LSTM), so both models see exactly the same degraded faces.
    """
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new report path to preserve previous evaluation")
    model, metadata = load_checkpoint(checkpoint, device)
    if metadata["stage"] != "temporal":
        raise ValueError("Robustness testing needs the trained temporal checkpoint")
    amp = use_amp(device, amp)
    folder = Path(folder)
    rows = [r for r in read_index(folder)["videos"] if r["split"] == split]
    probes = assign_domains([{k: r[k] for k in ("dataset", "video_id", "label")} for r in rows], metadata["training_groups"])
    conditions = []
    for name, kind, level in ROBUSTNESS_CONDITIONS:
        temporal, spatial = [], []
        for row, probe in zip(rows, probes):
            crops = np.load(folder / row["crops_file"], mmap_mode="r", allow_pickle=False)[:max_frames]
            with np.load(folder / row["file"], allow_pickle=False) as data:
                timestamps, tracks = data["timestamps"][:max_frames], data["tracks"][:max_frames]
            batch = np.stack([degrade(crop, kind, level) for crop in crops])
            with torch.inference_mode(), autocast(amp):
                features = model.encode(normalise(batch).to(device))
                frame_scores = model.image_head(features).squeeze(-1).float().sigmoid()
                windows = [features[torch.as_tensor(idx[start:start + 16], device=features.device)]
                           for track in np.unique(tracks) for idx in [np.flatnonzero(tracks == track)]
                           for start in window_starts(timestamps[idx])]
                window_scores = model.temporal(torch.stack(windows)).float().sigmoid() if windows else None
            spatial.append({**probe, "score": float(frame_scores.mean())})
            if window_scores is not None:
                temporal.append({**probe, "score": float(window_scores.mean())})
        groups = {}
        for model_name, predictions, threshold in (("temporal", temporal, metadata["threshold_temporal"]),
                                                   ("spatial", spatial, metadata["threshold_spatial"])):
            groups[model_name] = {}
            for domain in sorted({d for p in predictions for d in p["domains"]}):
                selected = [p for p in predictions if domain in p["domains"]]
                if len({p["label"] for p in selected}) == 2:
                    groups[model_name][domain] = classification_metrics(
                        [p["label"] for p in selected], [p["score"] for p in selected], threshold)
        conditions.append({"name": name, "kind": kind, "level": level, "metrics": groups})
        overall = {m: g.get("All datasets", next(iter(g.values()), {})).get("roc_auc") for m, g in groups.items()}
        print(f"Robustness, {name}: ROC-AUC {overall}", flush=True)
    report = {"split": split, "unit": "video", "frames_per_video": max_frames, "applied_to": "224 x 224 face crops",
              "thresholds": {"temporal": metadata["threshold_temporal"], "spatial": metadata["threshold_spatial"]},
              "conditions": conditions, "checkpoint": str(checkpoint)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
