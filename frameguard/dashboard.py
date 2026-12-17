"""Local, read-only experiment dashboard with an optional inference endpoint."""

import base64
import importlib.util
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
from urllib.parse import parse_qs, urlsplit

from . import UNCERTAIN_MARGIN

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "dashboard"
INFERENCE_LOCK = threading.Lock()
PREDICTORS = {}  # checkpoint path -> (file mtime, loaded Predictor); used only while INFERENCE_LOCK is held
WARMED = threading.Event()  # cleared by serve() until the startup model load has finished
WARMED.set()
MAX_UPLOAD = 200 * 1024 * 1024
PROTOCOL_FRAMES = 256  # frame budget for checkpoints that predate the max_samples metadata field


def run_history(root, read, current_reports, current_experiment, current_histories):
    """One compact entry per training run, oldest first: archived runs (runs/archive/run*/), then the current one."""
    def in_group(prediction, group):
        return group in prediction.get("domains", [prediction.get("dataset")])

    def summarise(report, group):
        metrics = report["metrics"].get("temporal", {}).get(group, {})
        return {"group": group, "external": report.get("split") == "external",
                "temporal": {k: metrics.get(k) for k in ("count", "roc_auc", "accuracy", "f1", "recall", "false_positive_rate", "threshold")},
                "spatial_auc": report["metrics"].get("spatial", {}).get(group, {}).get("roc_auc"),
                "predictions": [[p["label"], p["score"], f'{p.get("dataset")}|{p.get("video_id")}']
                                for p in report["temporal_predictions"] if in_group(p, group)]}

    runs = []
    archived = [p for p in sorted((root / "runs/archive").glob("run*")) if p.is_dir()]
    for folder in archived + [root]:
        if folder == root:  # already read by snapshot(); reading again would repeat its warnings
            reports, experiment, history_files = current_reports, current_experiment, current_histories
        else:
            reports = [r for r in (read(p) for p in sorted((folder / "runs").glob("*.json")) if not p.name.endswith(".history.json"))
                       if isinstance(r, dict) and "metrics" in r and "temporal_predictions" in r]
            status = folder / "runs/experiment-status.json"
            experiment = read(status) if status.is_file() else None
            history_files = [{"name": p.name, "epochs": read(p)} for p in sorted((folder / "models").glob("*.history.json"))]
        tests = [r for r in reports if r.get("split") != "external"]
        if not tests:
            continue
        test = tests[0]
        groups = list(test["metrics"].get("temporal", {}))
        if not groups:
            continue
        known = "All datasets" if "All datasets" in groups else groups[0]
        unseen = [(test, g) for g in groups if "unseen" in g] + [(r, g) for r in reports if r.get("split") == "external"
                                                                 for g in r["metrics"].get("temporal", {})]
        histories = {h["name"].split(".")[0]: [e.get("validation", {}).get("roc_auc") for e in h["epochs"]]
                     for h in history_files if isinstance(h["epochs"], list)}
        model = folder / "models/temporal.pt"
        runs.append({"name": "current" if folder == root else folder.name,
                     "model": model.relative_to(root).as_posix() if model.is_file() else None,
                     "experiment": experiment,
                     "scored": len(test["temporal_predictions"]),
                     "total": len(test["temporal_predictions"]) + len(test.get("unassessed", [])),
                     "known": summarise(test, known),
                     "unseen": summarise(*unseen[0]) if unseen else None,
                     "groups": {g: {k: m.get(k) for k in ("count", "roc_auc", "accuracy", "recall", "false_positive_rate")}
                                for g, m in test["metrics"].get("temporal", {}).items()},
                     "histories": histories})
    return runs


def snapshot(root=ROOT):
    root = Path(root)
    warnings = []

    def read(path):
        try:
            if path.stat().st_size > 30 * 1024 * 1024:
                raise ValueError("Report exceeds 30 MB")
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            warnings.append(f"{path.name}: {error}")
            return None

    histories, reports = [], []
    for folder in (root / "models", root / "runs"):
        for path in sorted(folder.glob("*.history.json")):
            data = read(path)
            if isinstance(data, list):
                histories.append({"name": path.name, "epochs": data})
    for path in sorted((root / "runs").glob("*.json")):
        if path.name.endswith(".history.json"):
            continue
        data = read(path)
        if isinstance(data, dict) and "metrics" in data and "temporal_predictions" in data:
            reports.append({"name": path.name, "report": data})
    # A run's own inventory (copied in with Kaggle results) describes the current models; a local import is the fallback.
    inventory_path = next((p for p in (root / "runs/inventory.json", root / "data/imported/inventory.json") if p.is_file()), None)
    inventory = read(inventory_path) if inventory_path else None
    if isinstance(inventory, dict) and "prepared_videos" in inventory:
        prepared_count = inventory["prepared_videos"]
    else:
        prepared_path = root / "data/crops/index.json"
        prepared = read(prepared_path) if prepared_path.is_file() else None
        prepared_count = len(prepared.get("videos", [])) if isinstance(prepared, dict) else 0
    extras = {key: read(root / "runs" / name) if (root / "runs" / name).is_file() else None
              for key, name in (("robustness", "robustness.json"), ("ablation", "temporal-ablation.json"))}
    experiment_path = root / "runs/experiment-status.json"
    experiment = read(experiment_path) if experiment_path.is_file() else None
    dependencies = {name: importlib.util.find_spec(name) is not None for name in ("torch", "torchvision", "numpy", "cv2", "mediapipe", "sklearn")}
    checkpoints = [p.name for p in sorted((root / "models").glob("*.pt")) if p.is_file()]
    detector = (root / "models/blaze_face_short_range.tflite").is_file()
    return {"histories": histories, "reports": reports, "inventory": inventory, "warnings": warnings,
            "experiment": experiment,
            "prepared_videos": prepared_count,
            "dependencies": dependencies, "checkpoints": checkpoints, "detector": detector,
            "can_predict": bool(checkpoints and detector and all(dependencies.values())),
            "uncertain_margin": UNCERTAIN_MARGIN, "runs": run_history(root, read, [r["report"] for r in reports], experiment, histories), **extras}


def export_snapshot(root=ROOT):
    path = Path(root) / "dashboard/data.js"
    payload = json.dumps(snapshot(root), ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    path.write_text("window.FRAMEGUARD_DATA = " + payload + ";\n", encoding="utf-8")
    return path


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        expected = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if self.headers.get("Host") not in expected:
            return False
        origin = self.headers.get("Origin")
        return not origin or origin in {f"http://{host}" for host in expected}

    def send_bytes(self, status, payload, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, status, value):
        self.send_bytes(status, json.dumps(value, allow_nan=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if not self.allowed():
            return self.send_json(403, {"error": "Local dashboard access only"})
        path = urlsplit(self.path).path
        if path == "/api/state":
            return self.send_json(200, snapshot())
        files = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
                 "/face-mesh.js": ("face-mesh.js", "text/javascript"),
                 "/style.css": ("style.css", "text/css"), "/app.js": ("app.js", "text/javascript"),
                 "/charts.js": ("charts.js", "text/javascript"), "/data.js": ("data.js", "text/javascript")}
        if path not in files:
            return self.send_json(404, {"error": "Not found"})
        filename, mime = files[path]
        self.send_bytes(200, (ASSETS / filename).read_bytes(), mime + "; charset=utf-8")

    def do_POST(self):
        if not self.allowed():
            return self.send_json(403, {"error": "Local dashboard access only"})
        url = urlsplit(self.path)
        if url.path != "/api/predict":
            return self.send_json(404, {"error": "Not found"})
        state = snapshot()
        if not state["can_predict"]:
            return self.send_json(409, {"error": "Install dependencies and provide a trained checkpoint and face detector first."})
        query = parse_qs(url.query)
        checkpoint, run = query.get("checkpoint", [""])[0], query.get("run", [""])[0]
        suffix = Path(query.get("name", [""])[0]).suffix.lower()
        models = {r["name"]: r["model"] for r in state["runs"] if r["model"]}  # run=<name> scores with that run's own model
        if (run not in models if run else checkpoint not in state["checkpoints"]) or suffix not in {".jpg", ".jpeg", ".png", ".mp4"}:
            return self.send_json(400, {"error": "Choose a listed checkpoint or run and a JPG, PNG, or MP4 file."})
        model = ROOT / models[run] if run else ROOT / "models" / checkpoint
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.send_json(400, {"error": "Invalid upload size"})
        if self.headers.get("Transfer-Encoding") or not 0 < length <= MAX_UPLOAD:
            return self.send_json(413, {"error": "Upload limit is 200 MB; use the CLI for larger videos."})
        WARMED.wait()  # an upload during the startup load waits for it instead of being refused as busy
        if not INFERENCE_LOCK.acquire(blocking=False):
            return self.send_json(409, {"error": "An analysis is already running. Try again after it finishes."})
        try:
            from .infer import predict, verdict
            cache = ROOT / ".cache/uploads"
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache) as directory:
                media, result = Path(directory) / ("upload" + suffix), Path(directory) / "result.jsonl"
                self.connection.settimeout(120)
                with media.open("xb") as stream:
                    remaining = length
                    while remaining:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError("Incomplete upload")
                        stream.write(chunk)
                        remaining -= len(chunk)
                # Same frame budget the checkpoint was trained and evaluated with, so scores are comparable.
                predictor = loaded_predictor(model)
                frames = predictor.metadata.get("max_samples") or PROTOCOL_FRAMES
                predict(str(media), model, ROOT / "models/blaze_face_short_range.tflite", result,
                        max_samples=frames, predictor=predictor)
                records = [json.loads(line) for line in result.read_text(encoding="utf-8").splitlines()]
            heatmaps = []
            if query.get("heatmaps", [""])[0] == "1":
                heatmaps = [{**face, "png": base64.b64encode(face["png"]).decode("ascii")} for face in predictor.best_heatmaps()]
            self.send_json(200, {"records": records, "verdict": verdict(records), "max_frames": frames,
                                 "calibrated": False, "heatmaps": heatmaps})
        except (ValueError, OSError, RuntimeError, ImportError, KeyError) as error:
            self.send_json(400, {"error": str(error)})
        finally:
            INFERENCE_LOCK.release()


def loaded_predictor(checkpoint):
    """Load a checkpoint once and keep it; reload only when the file changes. Call with INFERENCE_LOCK held."""
    from .infer import Predictor
    stamp = checkpoint.stat().st_mtime_ns
    cached = PREDICTORS.get(checkpoint)
    if cached and cached[0] == stamp:
        return cached[1]
    if cached:
        cached[1].close()
    PREDICTORS[checkpoint] = (stamp, Predictor(checkpoint, ROOT / "models/blaze_face_short_range.tflite"))
    return PREDICTORS[checkpoint][1]


def warm_up():
    """Import torch and load the default checkpoint at startup, so the first upload does not wait ~10 s for it."""
    try:
        state = snapshot()
        checkpoints = state["checkpoints"] if state["can_predict"] else []
        if checkpoints:
            with INFERENCE_LOCK:
                loaded_predictor(ROOT / "models" / ("temporal.pt" if "temporal.pt" in checkpoints else checkpoints[0]))
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as error:
        print(f"Model warm-up skipped, the first upload will load it: {error}", flush=True)
    finally:
        WARMED.set()


def serve(port=8765, export=False):
    path = export_snapshot()
    if export:
        print(f"Dashboard snapshot: {path.parent / 'index.html'}")
        return
    # On Windows, SO_REUSEADDR lets a second server bind the same port and silently split requests with a stale one.
    ThreadingHTTPServer.allow_reuse_address = os.name != "nt"
    WARMED.clear()
    threading.Thread(target=warm_up, daemon=True).start()
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"FrameGuard dashboard: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
