"""Video-balanced training data and checkpoint-specific feature extraction."""

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .manifest import file_sha256
from .media import normalise
from .model import ModelConfig, load_checkpoint
from .temporal import window_starts


def read_index(folder, kind="crops"):
    folder = Path(folder)
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    if index.get("format") != 1 or index.get("config") != asdict(ModelConfig()):
        raise ValueError("Incompatible prepared data configuration")
    if kind == "features" and not index.get("checkpoint_sha256"):
        raise ValueError("Temporal training requires a checkpoint-specific feature cache")
    for row in index["videos"]:
        file = (folder / row["file"]).resolve()
        if not file.is_relative_to(folder.resolve()) or not file.is_file():
            raise ValueError(f"Invalid prepared data path: {file}")
        if kind == "crops" and row.get("crops_file"):
            crop_file = (folder / row["crops_file"]).resolve()
            if not crop_file.is_relative_to(folder.resolve()) or not crop_file.is_file():
                raise ValueError(f"Invalid crop path: {crop_file}")
        if kind == "crops" and row.get("pack") and not Path(row["pack"]).is_file():
            raise ValueError(f"Missing packed crops: {row['pack']}")
    return index


class PackedCrops:
    """One video's lossless WebP crops inside a crops.bin; indexing returns the same arrays as the raw .npy file."""

    def __init__(self, path, offsets):
        self.path, self.offsets = path, offsets

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        selected = range(len(self))[index]
        if isinstance(selected, int):
            return self[selected:selected + 1][0]
        if not len(selected) or selected.step != 1:
            raise IndexError("Packed crops support single items and non-empty contiguous slices")
        bounds = self.offsets[selected.start:selected.stop + 1]
        with open(self.path, "rb") as stream:
            stream.seek(int(bounds[0]))
            data = np.frombuffer(stream.read(int(bounds[-1] - bounds[0])), dtype=np.uint8)
        bounds = bounds - bounds[0]
        return np.stack([cv2.cvtColor(cv2.imdecode(data[a:b], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                         for a, b in zip(bounds[:-1], bounds[1:])])


def load_crops(folder, row):
    """A video's face crops, whichever way they were prepared: packed, memory-mapped .npy, or inside the .npz."""
    if row.get("crops_file"):
        return np.load(Path(folder) / row["crops_file"], mmap_mode="r", allow_pickle=False)
    with np.load(Path(folder) / row["file"], allow_pickle=False) as data:
        return PackedCrops(row["pack"], data["offsets"]) if row.get("pack") else data["crops"]


def augment(crop, rng=random):
    """Changes that re-shared media goes through: flips, rescaling, blur, colour shifts and JPEG re-compression.

    `crop` is an RGB uint8 face crop. Python's `random` is reseeded per DataLoader worker, so workers differ.
    """
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    size = crop.shape[0]
    if rng.random() < 0.3:
        small = max(32, int(size * rng.uniform(0.35, 0.8)))
        crop = cv2.resize(cv2.resize(crop, (small, small), interpolation=cv2.INTER_AREA), (size, size),
                          interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.25:
        crop = cv2.GaussianBlur(crop, (0, 0), rng.uniform(0.4, 1.6))
    if rng.random() < 0.5:
        crop = cv2.convertScaleAbs(crop, alpha=rng.uniform(0.75, 1.25), beta=rng.uniform(-25, 25))
    if rng.random() < 0.5:
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 90)])
        if ok:
            crop = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(crop)


def self_blend(crop, rng=random):
    """Self-blended image (after Shiohara and Yamasaki, CVPR 2022): a real face blended onto a slightly altered copy of
    itself, labelled manipulated. It carries the blending boundary that most face-swap methods leave, so the CNN learns
    that cue instead of one method's fingerprint.

    Landmark-free variant: crops store no facial landmarks, so the blend mask is a randomly sized, shifted, rotated and
    blurred ellipse over the face, which fills the central ~70% of each crop (20% margin on every side of the box).
    """
    size = crop.shape[0]
    source = crop.astype(np.float32)
    source = source * rng.uniform(0.85, 1.15) + np.array([rng.uniform(-14, 14) for _ in range(3)], np.float32)  # colour
    source = np.clip(source, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        source = cv2.GaussianBlur(source, (0, 0), rng.uniform(0.6, 1.6))
    else:
        soft = cv2.GaussianBlur(source, (0, 0), 1.0)
        source = cv2.addWeighted(source, 1.6, soft, -0.6, 0)  # sharpen
    scale, shift = rng.uniform(0.95, 1.05), [rng.uniform(-0.03, 0.03) * size for _ in range(2)]
    warp = cv2.getRotationMatrix2D((size / 2, size / 2), 0, scale); warp[:, 2] += shift
    source = cv2.warpAffine(source, warp, (size, size), borderMode=cv2.BORDER_REFLECT)  # misalign the copy
    mask = np.zeros((size, size), np.float32)
    centre = (int(size * (0.5 + rng.uniform(-0.04, 0.04))), int(size * (0.52 + rng.uniform(-0.04, 0.04))))
    axes = (int(size * rng.uniform(0.24, 0.34)), int(size * rng.uniform(0.30, 0.42)))
    cv2.ellipse(mask, centre, axes, rng.uniform(-15, 15), 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(3, 12)) * rng.choice((0.5, 0.75, 1.0, 1.0, 1.0))
    blended = source.astype(np.float32) * mask[..., None] + crop.astype(np.float32) * (1 - mask[..., None])
    return np.ascontiguousarray(np.clip(blended, 0, 255).astype(np.uint8))


class Samples(Dataset):
    def __init__(self, folder, split, temporal=False, augment=False, sbi=0.0):
        if (augment or sbi) and temporal:
            raise ValueError("Augmentation applies to spatial crops only; temporal training uses cached features")
        self.folder, self.temporal, self.augment, self.sbi = Path(folder), temporal, augment, sbi
        self.index = read_index(folder, "features" if temporal else "crops")
        self.videos = [row for row in self.index["videos"] if row["split"] == split]
        self.samples = []
        for video, row in enumerate(self.videos):
            with np.load(self.folder / row["file"], allow_pickle=False) as data:
                if temporal:
                    for track in np.unique(data["tracks"]):
                        indices = np.flatnonzero(data["tracks"] == track)
                        for start in window_starts(data["timestamps"][indices]):
                            self.samples.append((video, indices[start:start + 16]))
                else:
                    count = row["frames"] if row.get("crops_file") or row.get("pack") else len(data["crops"])
                    self.samples.extend((video, i) for i in range(count))
        self.cached_video, self.cached_data = None, None
        if not self.samples:
            raise ValueError(f"No {'continuous windows' if temporal else 'face crops'} for split {split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        video, selected = self.samples[index]
        if video != self.cached_video:
            row = self.videos[video]
            if self.temporal:
                with np.load(self.folder / row["file"], allow_pickle=False) as data:
                    self.cached_data = data["features"].copy()
            else:
                self.cached_data = load_crops(self.folder, row)
            self.cached_video = video
        if self.temporal:
            value = torch.from_numpy(self.cached_data[selected].copy()).float()
        else:
            crop, label = self.cached_data[selected], self.videos[video]["label"]
            if self.sbi and label == 0 and random.random() < self.sbi:
                crop, label = self_blend(crop), 1  # a real face turned into a self-blended fake
            crop = augment(crop) if self.augment else crop.copy()
            value = normalise(crop[None])[0]
            return value, torch.tensor(label, dtype=torch.float32), video
        return value, torch.tensor(self.videos[video]["label"], dtype=torch.float32), video

    def balanced_sampler(self, num_samples=None):
        """Dataset-and-class balanced, then video-balanced sampling with replacement.

        Every (dataset, label) bucket gets an equal share of draws, so no source or class dominates;
        with a single dataset this is plain class balancing. num_samples defaults to one draw per
        stored sample (the original epoch length).
        """
        counts = Counter(video for video, _ in self.samples)
        bucket = lambda v: (self.videos[v]["dataset"], self.videos[v]["label"])
        buckets = Counter(bucket(v) for v in counts)
        if {label for _, label in buckets} != {0, 1}:
            raise ValueError("Training requires videos from both classes")
        weights = [1 / (counts[v] * buckets[bucket(v)]) for v, _ in self.samples]
        return WeightedRandomSampler(weights, num_samples or len(weights), replacement=True)


def cache_features(folder, checkpoint, output, device="cpu"):
    folder, output = Path(folder), Path(output)
    index = read_index(folder)
    model, metadata = load_checkpoint(checkpoint, device)
    if metadata["stage"] != "spatial":
        raise ValueError("Feature cache must use the spatial baseline checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    completed = []
    for row in index["videos"]:
        with np.load(folder / row["file"], allow_pickle=False) as data:
            features, logits = [], []
            crops = load_crops(folder, row)
            with torch.inference_mode():
                for start in range(0, len(crops), 16):
                    encoded = model.encode(normalise(crops[start:start + 16].copy()).to(device))
                    features.append(encoded.cpu().numpy())
                    logits.append(model.image_head(encoded).squeeze(-1).cpu().numpy())
            np.savez_compressed(output / row["file"], features=np.concatenate(features),
                                spatial_logits=np.concatenate(logits), timestamps=data["timestamps"], tracks=data["tracks"])
        completed.append(row)
        print(f"Cached {len(completed)}/{len(index['videos'])}", flush=True)
    index.update(videos=completed, checkpoint_sha256=file_sha256(checkpoint), augmentation="none")
    (output / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
