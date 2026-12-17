"""Requires the real ML stack; never downloads weights or substitutes fake libraries."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("torch", "torchvision", "cv2", "numpy", "sklearn"))


@unittest.skipUnless(AVAILABLE, "ML dependencies unavailable; install requirements.txt")
class MLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)

    def test_verdict_uses_temporal_windows_like_evaluation(self):
        from frameguard.infer import verdict
        spatial = {"mode": "spatial", "score": 0.9, "threshold": 0.4}
        window = lambda score: {"mode": "temporal", "score": score, "threshold": 0.2}
        result = verdict([{"faces": [spatial]}, {"faces": [window(0.1), window(0.4)]}], margin=0)
        self.assertEqual((result["label"], result["mode"], result["units"], result["max_faces"]), ("manipulated", "temporal", 2, 2))
        self.assertAlmostEqual(result["score"], 0.25)
        self.assertEqual(verdict([{"faces": [spatial]}], margin=0)["mode"], "spatial")
        # Default band: 0.25 vs threshold 0.2 is too close to call; 0.9 and 0.01 are clear.
        self.assertEqual(verdict([{"faces": [window(0.1), window(0.4)]}])["label"], "uncertain")
        self.assertEqual(verdict([{"faces": [window(0.9)]}])["label"], "manipulated")
        self.assertEqual(verdict([{"faces": [window(0.01)]}])["label"], "real")
        low, high = verdict([{"faces": [window(0.5)]}])["uncertain_range"]
        self.assertTrue(0 < low < 0.2 < high < 1)
        self.assertEqual(verdict([{"faces": []}])["label"], "unable_to_assess")

    def test_predict_reuses_a_loaded_predictor_with_fresh_tracking(self):
        import cv2
        import numpy as np
        from frameguard.infer import predict
        from frameguard.temporal import Tracker

        class Loaded:
            tracker = cuts = "previous file"
            closed = False
            def assess(self, frame, timestamp=None):
                return {"status": "assessed", "faces": []}
            def close(self):
                self.closed = True

        loaded = Loaded()
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "face.png"
            cv2.imwrite(str(image), np.zeros((8, 8, 3), np.uint8))
            predict(str(image), "unused.pt", "unused.tflite", Path(directory) / "out.jsonl", predictor=loaded)
        self.assertIsInstance(loaded.tracker, Tracker)
        self.assertFalse(loaded.closed)

    def test_heatmap_uses_each_faces_highest_scoring_frame(self):
        import cv2
        import numpy as np
        import torch
        from frameguard.infer import Predictor
        from frameguard.media import SceneCuts, normalise
        from frameguard.model import FrameGuard
        from frameguard.temporal import Tracker

        crops = {value: np.full((224, 224, 3), value, np.uint8) for value in (40, 200)}

        class Detector:
            def detect(self, frame):
                return [((10, 10, 50, 50), crops[int(frame[0, 0, 0])])]

        torch.manual_seed(0)
        predictor = Predictor.__new__(Predictor)
        predictor.model, predictor.device, predictor.detector = FrameGuard().eval(), "cpu", Detector()
        predictor.metadata = {"stage": "spatial", "threshold_spatial": 0.5}
        predictor.tracker, predictor.cuts, predictor.best = Tracker(), SceneCuts(), {}
        for timestamp, value in ((0.0, 40), (0.125, 200)):
            frame = np.full((64, 64, 3), 90, np.uint8)
            frame[0, 0, 0] = value  # one marker pixel picks the crop; the frames stay alike, so no scene cut
            predictor.assess(frame, timestamp)
        with torch.inference_mode():
            scores = {v: predictor.model(normalise(c[None])).sigmoid().item() for v, c in crops.items()}
        top = max(scores, key=scores.get)
        (face,) = predictor.best_heatmaps()
        self.assertEqual((face["frames"], face["timestamp"]), (2, 0.0 if top == 40 else 0.125))
        self.assertAlmostEqual(face["spatial_score"], scores[top], places=5)
        image = cv2.imdecode(np.frombuffer(face["png"], np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, (224, 224, 3))

    def test_augment_keeps_shape_and_type(self):
        import random
        import numpy as np
        from frameguard.data import augment
        crop = np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        for seed in range(20):
            out = augment(crop, random.Random(seed))
            self.assertEqual((out.shape, out.dtype), ((224, 224, 3), np.uint8))
            self.assertTrue(out.flags["C_CONTIGUOUS"])
        self.assertTrue(np.array_equal(augment(crop, random.Random(3)), augment(crop, random.Random(3))))

    def test_domains_split_unseen_method_from_totals(self):
        from frameguard.evaluate import assign_domains
        trained = [{"dataset": "FaceForensics++", "video_id": v} for v in ("original/000", "Deepfakes/000_001")]
        predictions = [{"dataset": "FaceForensics++", "video_id": "original/010", "label": 0},
                       {"dataset": "FaceForensics++", "video_id": "Deepfakes/010_011", "label": 1},
                       {"dataset": "FaceForensics++", "video_id": "FaceShifter/010_011", "label": 1},
                       {"dataset": "DFDC", "video_id": "p/a.mp4", "label": 0}]
        domains = [p["domains"] for p in assign_domains(predictions, trained)]
        self.assertEqual(domains[0], ["FaceForensics++", "All datasets", "FF++ Deepfakes", "FF++ FaceShifter (unseen method)"])
        self.assertEqual(domains[1], ["FaceForensics++", "All datasets", "FF++ Deepfakes"])
        self.assertEqual(domains[2], ["FF++ FaceShifter (unseen method)"])
        self.assertEqual(domains[3], ["DFDC", "All datasets"])

    def test_self_blend_changes_face_not_border(self):
        import random
        import numpy as np
        from frameguard.data import self_blend
        rng = np.random.default_rng(1)
        crop = (rng.random((224, 224, 3)) * 255).astype(np.uint8)
        out = self_blend(crop, random.Random(4))
        self.assertEqual((out.shape, out.dtype), ((224, 224, 3), np.uint8))
        change = np.abs(out.astype(int) - crop.astype(int))
        self.assertLess(change[:10, :10].mean(), 1)        # corners lie outside the blend mask
        self.assertGreater(change[100:124, 100:124].mean(), 2)  # the face centre is blended
        self.assertTrue(np.array_equal(out, self_blend(crop, random.Random(4))))

    def test_degrade_keeps_shape_and_loses_detail(self):
        import cv2
        import numpy as np
        from frameguard.evaluate import ROBUSTNESS_CONDITIONS, degrade
        crop = (np.indices((224, 224)).sum(0) % 2 * 255).astype(np.uint8)[..., None].repeat(3, 2)  # fine checkerboard
        sharpness = lambda image: cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
        for _, kind, level in ROBUSTNESS_CONDITIONS:
            out = degrade(crop, kind, level)
            self.assertEqual((out.shape, out.dtype), ((224, 224, 3), np.uint8))
        self.assertTrue(np.array_equal(degrade(crop, "none", None), crop))
        self.assertLess(sharpness(degrade(crop, "scale", 0.25)), sharpness(crop) / 10)
        self.assertLess(sharpness(degrade(crop, "jpeg", 15)), sharpness(crop))

    @unittest.skipUnless(Path("models/blaze_face_short_range.tflite").is_file(), "face detector asset not downloaded")
    def test_missing_yunet_fallback_is_reported(self):
        from frameguard.media import FaceDetector, detector_name
        with self.assertRaisesRegex(ValueError, "YuNet"):
            FaceDetector("models/blaze_face_short_range.tflite", "models/missing-yunet.onnx")
        self.assertEqual((detector_name(), detector_name("y.onnx")), ("blazeface", "blazeface+yunet"))

    def test_rgb_preprocessing(self):
        import numpy as np
        from frameguard.media import normalise
        crops = np.zeros((1, 224, 224, 3), dtype=np.uint8)
        crops[..., 0] = 255
        tensor = normalise(crops)
        self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))
        self.assertAlmostEqual(tensor[0, 0, 0, 0].item(), (1 - 0.485) / 0.229, places=5)
        self.assertAlmostEqual(tensor[0, 2, 0, 0].item(), -0.406 / 0.225, places=5)

    def test_temporal_gradient_and_update(self):
        import torch
        from frameguard.model import FrameGuard
        model = FrameGuard()
        values = torch.randn(2, 16, 1280)
        before = model.sequence_head.weight.detach().clone()
        optimizer = torch.optim.AdamW(list(model.lstm.parameters()) + list(model.sequence_head.parameters()), lr=0.01)
        logits = model.temporal(values)
        self.assertEqual(tuple(logits.shape), (2,))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1.]))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.sequence_head.weight))

    def test_cnn_shape_and_checkpoint_roundtrip(self):
        import torch
        from frameguard.model import FrameGuard, save_checkpoint, load_checkpoint
        model = FrameGuard().eval()
        value = torch.zeros(1, 3, 224, 224)
        with torch.inference_mode():
            expected = model(value)
            self.assertEqual(tuple(model.encode(value).shape), (1, 1280))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            save_checkpoint(checkpoint, model, {"stage": "spatial", "threshold_spatial": 0.5})
            loaded, _ = load_checkpoint(checkpoint)
            with torch.inference_mode():
                torch.testing.assert_close(loaded(value), expected)

    def test_invalid_sequence_shape_rejected(self):
        import torch
        from frameguard.model import FrameGuard
        with self.assertRaisesRegex(ValueError, "16, 1280"):
            FrameGuard().temporal(torch.zeros(1, 15, 1280))

    def test_metrics_and_threshold(self):
        from frameguard.metrics import classification_metrics, select_threshold, diagnostic_curves
        labels, scores = [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]
        threshold = select_threshold(labels, scores)
        result = classification_metrics(labels, scores, threshold)
        self.assertEqual(result["roc_auc"], 1)
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["specificity"], 1)
        self.assertEqual(diagnostic_curves(labels, scores)["average_precision"], 1)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertIsNone(classification_metrics([0], [0.2], 0.5)["roc_auc"])

    def test_untrained_checkpoint_rejected(self):
        from frameguard.model import FrameGuard, save_checkpoint, load_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "untrained.pt"
            save_checkpoint(checkpoint, FrameGuard(), {})
            with self.assertRaisesRegex(ValueError, "not a trained"):
                load_checkpoint(checkpoint)

    def test_temporal_training_and_evaluation_pipeline(self):
        import json
        from dataclasses import asdict
        import numpy as np
        from frameguard.model import FrameGuard, ModelConfig, save_checkpoint
        from frameguard.manifest import file_sha256
        from frameguard.train import train
        from frameguard.evaluate import evaluate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spatial = root / "spatial.pt"
            save_checkpoint(spatial, FrameGuard(), {"stage": "spatial", "threshold_spatial": 0.5})
            rows = []
            for split in ("train", "val", "test"):
                for label in (0, 1):
                    name = f"{split}_{label}"
                    rng = np.random.default_rng(label)
                    np.savez_compressed(root / f"{name}.npz", features=rng.normal(size=(16, 1280)).astype(np.float32),
                                        spatial_logits=np.full(16, label * 2 - 1, dtype=np.float32),
                                        timestamps=np.arange(16) / 8, tracks=np.zeros(16, dtype=np.int64))
                    rows.append(dict(dataset="synthetic-test-fixture", video_id=name, source_ids=name,
                                     identity_ids="", split=split, label=label, file=f"{name}.npz"))
            index = dict(format=1, config=asdict(ModelConfig()), videos=rows, rejected=[],
                         checkpoint_sha256=file_sha256(spatial), manifest_sha256="synthetic-test-only")
            (root / "index.json").write_text(json.dumps(index), encoding="utf-8")
            checkpoint = root / "temporal.pt"
            train(root, checkpoint, "temporal", spatial, epochs=1, batch_size=2)
            report = root / "report.json"
            evaluate(root, checkpoint, report, batch_size=2)
            result = json.loads(report.read_text())
            self.assertEqual(len(result["temporal_predictions"]), 2)
            self.assertEqual(result["unassessed"], [])
            self.assertIn("curves", result)
            image = result["image_level"]
            self.assertEqual(image["metrics"]["synthetic-test-fixture"]["frames"], 32)
            self.assertEqual(image["metrics"]["synthetic-test-fixture"]["site_threshold"]["roc_auc"], 1.0)
            self.assertIn("frame_threshold", image["metrics"]["synthetic-test-fixture"])
            # The same fixture as prepared face crops: robustness re-scores degraded crops, SBI relabels real crops.
            from frameguard.data import Samples
            from frameguard.evaluate import robustness
            from frameguard.ablation import ablate_temporal
            crops = root / "crops"
            crops.mkdir()
            crop_rows = []
            for row in rows:
                np.save(crops / f"{row['video_id']}.crops.npy", np.full((16, 224, 224, 3), 60 + 120 * row["label"], np.uint8))
                np.savez_compressed(crops / row["file"], timestamps=np.arange(16) / 8, tracks=np.zeros(16, dtype=np.int64))
                crop_rows.append({**row, "crops_file": f"{row['video_id']}.crops.npy", "frames": 16})
            (crops / "index.json").write_text(json.dumps({**index, "videos": crop_rows}), encoding="utf-8")
            robustness(crops, checkpoint, root / "robustness.json")
            conditions = json.loads((root / "robustness.json").read_text())["conditions"]
            self.assertEqual([c["name"] for c in conditions][:2], ["Original", "JPEG quality 75"])
            self.assertIn("synthetic-test-fixture", conditions[0]["metrics"]["temporal"])
            self.assertEqual({Samples(crops, "train", sbi=1.0)[i][1].item() for i in range(32)}, {1.0})
            self.assertEqual({Samples(crops, "train")[i][1].item() for i in range(16)}, {0.0})
            ablation = ablate_temporal(root, checkpoint, root / "ablation.json", windows=(8, 16), seeds=(0,), epochs=1)
            self.assertEqual([(v["cell"], v["window"]) for v in ablation["variants"]], [("lstm", 8), ("lstm", 16), ("gru", 8), ("gru", 16)])
            self.assertIn(ablation["selected"]["window"], (8, 16))
            history = json.loads(checkpoint.with_suffix('.history.json').read_text())
            self.assertIn('validation_loss', history[0])
            self.assertIn('training_accuracy', history[0])
            self.assertEqual(history[0]['training_samples'], 2)


    def test_sampler_epoch_length_and_amp_guard(self):
        import json
        from dataclasses import asdict
        import numpy as np
        from frameguard.data import Samples
        from frameguard.model import ModelConfig
        from frameguard.train import use_amp
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for label, frames in ((0, 10), (1, 30)):
                name = f"train_{label}"
                np.savez_compressed(root / f"{name}.npz", crops=np.zeros((frames, 224, 224, 3), dtype=np.uint8),
                                    timestamps=np.arange(frames) / 8, tracks=np.zeros(frames, dtype=np.int64))
                rows.append(dict(dataset="synthetic-test-fixture", video_id=name, source_ids=name, identity_ids="",
                                 split="train", label=label, file=f"{name}.npz"))
            index = dict(format=1, config=asdict(ModelConfig()), videos=rows, rejected=[], manifest_sha256="test")
            (root / "index.json").write_text(json.dumps(index), encoding="utf-8")
            samples = Samples(root, "train")
            self.assertEqual(len(samples), 40)
            self.assertEqual(len(list(samples.balanced_sampler())), 40)
            drawn = list(samples.balanced_sampler(2000))
            self.assertEqual(len(drawn), 2000)
            fake_share = sum(samples.videos[samples.samples[i][0]]["label"] for i in drawn) / len(drawn)
            self.assertAlmostEqual(fake_share, 0.5, delta=0.06)
        self.assertFalse(use_amp("cpu", None))
        self.assertTrue(use_amp("cuda", None))
        self.assertFalse(use_amp("cuda", False))
        with self.assertRaises(ValueError):
            use_amp("cpu", True)

    def fake_preparation(self, root):
        """Seven one-face 'videos' (the third has none) with a stand-in detector; returns the manifest path."""
        import csv
        from unittest import mock
        import numpy as np
        from frameguard.manifest import FIELDS
        with open(root / "manifest.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            for i in range(7):
                (root / f"{i}.mp4").write_bytes(b"x")
                writer.writerow(dict(path=f"{i}.mp4", dataset="synthetic-test-fixture", video_id=str(i), source_ids=str(i),
                                     identity_ids="", label=i % 2, split="train"))

        def frames(path, max_samples):
            rng = np.random.default_rng(int(Path(path).stem))
            for i in range(16 + int(Path(path).stem)):
                yield i / 8 + 1e-9, np.full((240, 240, 3), int(Path(path).stem) * 10, np.uint8) if Path(path).stem == "2"                     else rng.integers(0, 256, (240, 240, 3), dtype=np.uint8)
        detector = mock.Mock()
        detector.detect.side_effect = lambda frame: [] if (frame == 20).all() else [((5, 5, 229, 229), frame[5:229, 5:229].copy())]
        for patch in (mock.patch("frameguard.prepare.video_frames", frames),
                      mock.patch("frameguard.prepare.FaceDetector", lambda *_: detector)):
            patch.start()
            self.addCleanup(patch.stop)
        return root / "manifest.csv"

    def test_joined_shards_equal_an_unsplit_preparation(self):
        import json
        import numpy as np
        from frameguard.data import Samples, load_crops, read_index
        from frameguard.prepare import join_shards, prepare
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fake_preparation(root)
            prepare(manifest, root / "whole", "detector", 64)
            for i in range(3):
                prepare(manifest, root / f"part{i}", "detector", 64, shard=(i, 3))
            join_shards([root / f"part{i}" for i in (2, 0, 1)], root / "joined")
            whole, joined = read_index(root / "whole"), read_index(root / "joined")
            self.assertEqual([r["video_id"] for r in joined["videos"]], ["0", "1", "3", "4", "5", "6"])
            self.assertEqual([r["video_id"] for r in joined["rejected"]], ["2"])
            for a, b in zip(whole["videos"], joined["videos"]):
                self.assertEqual({k: v for k, v in a.items() if k != "crops_file"}, {k: v for k, v in b.items() if k != "pack"})
                raw, packed = load_crops(root / "whole", a), load_crops(root / "joined", b)
                self.assertEqual(len(raw), len(packed))
                np.testing.assert_array_equal(raw[:], packed[:])
                np.testing.assert_array_equal(raw[5:9], packed[5:9])
                np.testing.assert_array_equal(raw[:100], packed[:100])
                np.testing.assert_array_equal(raw[-1], packed[-1])
                with np.load(root / "whole" / a["file"]) as x, np.load(root / "joined" / b["file"]) as y:
                    np.testing.assert_array_equal(x["timestamps"], y["timestamps"])
                    np.testing.assert_array_equal(x["tracks"], y["tracks"])
            raw, packed = Samples(root / "whole", "train"), Samples(root / "joined", "train")
            self.assertEqual(len(raw), len(packed))
            for i in (0, 20, len(raw) - 1):
                self.assertTrue((raw[i][0] == packed[i][0]).all())
            del raw, packed  # Windows cannot delete a memory-mapped file

            with self.assertRaisesRegex(ValueError, "every preparation part"):
                join_shards([root / "part0", root / "part1"], root / "missing")
            index = json.loads((root / "part1/index.json").read_text())
            (root / "part1/index.json").write_text(json.dumps({**index, "complete": False}))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                join_shards([root / f"part{i}" for i in range(3)], root / "partial")

    def test_failed_write_stops_preparation(self):
        # A disk that turned read-only mid-run once made every later video count as "rejected".
        from unittest import mock
        from frameguard.prepare import prepare
        with tempfile.TemporaryDirectory() as directory:
            manifest = self.fake_preparation(Path(directory))
            with mock.patch("frameguard.prepare.np.save", side_effect=OSError(30, "Read-only file system")):
                with self.assertRaises(OSError):
                    prepare(manifest, Path(directory) / "crops", "detector", 64)


if __name__ == "__main__":
    unittest.main()
