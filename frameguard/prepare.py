"""Decode a validated video manifest into explicitly labelled face tracks."""

from dataclasses import asdict
import io
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from .manifest import file_sha256, read_manifest
from .media import FaceDetector, SceneCuts, detector_name, video_frames
from .model import ModelConfig
from .temporal import Tracker

_WORKER = {}
PACK = "crops.bin"


def _start_worker(detector_path, output, max_samples, pooled=False, fallback_path=None, pack=False):
    if pooled:
        import cv2
        cv2.setNumThreads(1)  # one decode thread per process; parallelism comes from the process pool
    _WORKER.update(detector=FaceDetector(detector_path, fallback_path), output=Path(output), max_samples=max_samples, pack=pack)


def _encode(crop):
    """Lossless WebP. JPEG is not an option: even at quality 95 it moves the CNN's scores."""
    from PIL import Image
    stream = io.BytesIO()
    Image.fromarray(crop).save(stream, "WEBP", lossless=True, quality=0, method=2)
    return stream.getvalue()


def _prepare_one(item):
    """Returns (accepted: bool, row, encoded crops or None) for one manifest row; runs in a worker or the main process."""
    index, row = item
    detector, output, max_samples = _WORKER["detector"], _WORKER["output"], _WORKER["max_samples"]
    tracker, cuts = Tracker(), SceneCuts()
    crops, times, track_ids = [], [], []
    no_faces = 0
    try:
        for timestamp, frame in video_frames(row["path"], max_samples):
            faces = detector.detect(frame)
            if len(faces) > 1:
                raise ValueError("Multiple usable faces: target identity is ambiguous; video excluded")
            ids = tracker.update([box for box, _ in faces], timestamp, cuts.update(frame))
            if not faces:
                no_faces += 1
            for key, (_, crop) in zip(ids, faces):
                crops.append(crop)
                times.append(timestamp)
                track_ids.append(key)
        if not crops:
            raise ValueError("No usable faces")
    except (ValueError, OSError) as error:
        return False, {**row, "reason": str(error)}, None
    # Writing stays outside the try: a full or read-only disk must stop the run, not count as a rejected video.
    filename = f"{index:06d}.npz"
    row = {**row, "file": filename, "frames": len(crops), "no_face_samples": no_faces}
    if _WORKER["pack"]:
        return True, {**row, "timestamps": times, "tracks": track_ids}, [_encode(crop) for crop in crops]
    crops_file = f"{index:06d}.crops.npy"
    # Memory mapping avoids decompressing an entire video for each randomly sampled frame.
    np.save(output / crops_file, np.stack(crops), allow_pickle=False)
    np.savez_compressed(output / filename, timestamps=np.array(times), tracks=np.array(track_ids))
    return True, {**row, "crops_file": crops_file}, None


def prepare(manifest, output, detector_path, max_samples=256, workers=1, fallback_path=None, shard=None):
    """shard=(i, n): prepare only every n-th video, starting at the i-th (0-based), into one lossless crops.bin plus
    index.json. join_shards turns all n results into one training folder."""
    if max_samples < 16:
        raise ValueError("max_samples must be at least 16")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if shard is not None and not 0 <= shard[0] < shard[1]:
        raise ValueError("shard must be (i, n) with 0 <= i < n")
    rows = list(enumerate(read_manifest(manifest)))
    if shard is not None:
        rows = rows[shard[0]::shard[1]]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    prepared, rejected = [], []
    pack = open(output / PACK, "wb") if shard is not None else None
    complete = False
    started = time.perf_counter()
    pool = None
    try:
        if workers == 1:
            _start_worker(detector_path, output, max_samples, fallback_path=fallback_path, pack=pack is not None)
            results = map(_prepare_one, rows)
        else:
            pool = multiprocessing.get_context("spawn").Pool(workers, _start_worker, (detector_path, str(output), max_samples, True, fallback_path and str(fallback_path), pack is not None))
            results = pool.imap(_prepare_one, rows, chunksize=4)  # ordered, so the index stays deterministic
        for done, (accepted, entry, encoded) in enumerate(results, start=1):
            if encoded is not None:
                entry["offsets"] = [pack.tell()]
                for crop in encoded:
                    pack.write(crop)
                    entry["offsets"].append(pack.tell())
            (prepared if accepted else rejected).append(entry)
            if done % 25 == 0 or done == len(rows):
                elapsed = time.perf_counter() - started
                eta = elapsed / done * (len(rows) - done)
                size = f" | {pack.tell() / 1e9:.1f} GB, about {pack.tell() / 1e9 / done * len(rows):.1f} GB at the end" if pack else ""
                print(f"Prepared {done}/{len(rows)}: accepted={len(prepared)} rejected={len(rejected)} | "
                      f"{done / elapsed:.2f} videos/s | elapsed {elapsed / 60:.0f} min | ETA {eta / 60:.0f} min{size}", flush=True)
        if pack is not None:
            pack.close()  # flushes: a write error surfaces here, before the part is marked complete
        complete = True
    finally:
        if pool is not None:
            pool.terminate()
        elif "detector" in _WORKER:
            _WORKER.pop("detector").close()
        report = {"format": 1, "manifest_sha256": file_sha256(manifest), "config": asdict(ModelConfig()),
                  "max_samples": max_samples, "detector": detector_name(fallback_path), "videos": prepared, "rejected": rejected}
        if shard is not None:
            report.update(shard=list(shard), complete=complete, rows=len(rows))
        (output / "index.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not prepared:
        raise ValueError(f"No usable videos; inspect {output / 'index.json'}")


def join_shards(folders, output):
    """Combine the outputs of prepare(shard=...) into one folder that training reads like any other prepared folder.

    The crops stay where they are (each row points at its crops.bin); only small per-video files are written.
    """
    folders, output = [Path(folder).resolve() for folder in folders], Path(output)
    indexes = [json.loads((folder / "index.json").read_text(encoding="utf-8")) for folder in folders]
    parts = sorted(tuple(index.get("shard", ())) for index in indexes)
    if not parts or not parts[0] or parts != [(i, parts[0][1]) for i in range(parts[0][1])]:
        raise ValueError(f"Need every preparation part exactly once; found {parts}")
    for key in ("format", "manifest_sha256", "config", "max_samples", "detector"):
        if any(index[key] != indexes[0][key] for index in indexes):
            raise ValueError(f"Preparation parts differ in {key}; they come from different settings or datasets")
    for folder, index in zip(folders, indexes):
        end = index["videos"][-1]["offsets"][-1] if index["videos"] else 0
        if not index["complete"] or len(index["videos"]) + len(index["rejected"]) != index["rows"] or (folder / PACK).stat().st_size != end:
            raise ValueError(f"Preparation part is incomplete: {folder}")
    output.mkdir(parents=True, exist_ok=False)
    videos = []
    for folder, index in zip(folders, indexes):
        for row in index["videos"]:
            np.savez_compressed(output / row["file"], timestamps=np.array(row.pop("timestamps")),
                                tracks=np.array(row.pop("tracks")), offsets=np.array(row.pop("offsets"), dtype=np.int64))
            videos.append({**row, "pack": str(folder / PACK)})
    videos.sort(key=lambda row: row["file"])  # manifest order, as in an unsplit run
    report = {key: indexes[0][key] for key in ("format", "manifest_sha256", "config", "max_samples", "detector")}
    report.update(videos=videos, rejected=[row for index in indexes for row in index["rejected"]])
    (output / "index.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Joined {len(folders)} parts: accepted={len(videos)} rejected={len(report['rejected'])}", flush=True)
