"""Serve the local browser demo and run the project's existing classifiers."""

import argparse
import csv
import json
import re
import threading
import time
from collections import deque
from functools import cached_property
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import mediapipe as mp
import numpy as np
import torch

from . import sign_phrase_translator as signs
from .main import CLASSES as GESTURE_LABELS
from .main import DATA_PATH as GESTURE_DATA
from .main import MODEL_PATH as GESTURE_MODEL
from .main import GestureMLP, normalize_landmarks


WEB = Path(__file__).with_name("studio")
LIVE_ROUTE = re.compile(r"/api/live/(signs|gestures)/([0-9a-f]{32})")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/studio.css": ("studio.css", "text/css; charset=utf-8"),
    "/studio.js": ("studio.js", "text/javascript; charset=utf-8"),
    "/standby.webp": ("standby.webp", "image/webp"),
}


def result_for(probabilities, labels):
    return {
        "label": labels[int(probabilities.argmax())],
        "score": float(probabilities.max()),
    }


class Studio:
    def __init__(self, root):
        self.root = root
        self.lock = threading.Lock()
        self.trackers = {}
        self.sample_results = {}
        self.models = {
            "signs": signs.load_model(root / signs.MODEL_PATH),
            "gestures": GestureMLP().eval(),
        }
        self.models["gestures"].load_state_dict(
            torch.load(root / GESTURE_MODEL, map_location="cpu", weights_only=True)
        )
        self.labels = {"signs": signs.CLASSES, "gestures": GESTURE_LABELS}

    @cached_property
    def sign_sample(self):
        directory = self.root / "data" / "asl_citizen"
        manifest = directory / "manifest.csv"
        if manifest.is_file():
            with manifest.open(encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    if row["split"] == "test" and row["label"] == "Hello":
                        path = (directory / row["clip"]).resolve()
                        if path.is_relative_to(directory.resolve()) and path.is_file():
                            return path
        return None

    def classify(self, mode, features):
        with torch.inference_mode():
            probabilities = self.models[mode](torch.from_numpy(features).unsqueeze(0))
            return result_for(probabilities.softmax(dim=1)[0], self.labels[mode])

    def sample(self, mode):
        with self.lock:
            if mode not in self.sample_results:
                if mode == "signs" and self.sign_sample:
                    features = signs.video_features(self.sign_sample)
                    if not len(features):
                        return None
                    probabilities = signs.clip_probabilities(self.models[mode], [features])[0]
                    self.sample_results[mode] = result_for(probabilities, self.labels[mode])
                elif mode == "gestures":
                    with (self.root / GESTURE_DATA).open(encoding="utf-8") as source:
                        rows = csv.reader(source)
                        next(rows)
                        examples = list(islice(rows, 128))
                    if not examples:
                        return None
                    # Pick a recognizable example for the walkthrough.
                    features, result = max(
                        (self.gesture_example(row) for row in examples),
                        key=lambda example: example[1]["matches"] * example[1]["score"],
                    )
                    del result["matches"]
                    result["points"] = features.reshape(21, 3)[:, :2].tolist()
                    self.sample_results[mode] = result
            return self.sample_results.get(mode)

    def gesture_example(self, row):
        features = np.array(row[1:], dtype=np.float32)
        result = self.classify("gestures", features)
        result["matches"] = result["label"] == GESTURE_LABELS[int(row[0])]
        return features, result

    def live(self, mode, session, frame):
        rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        with self.lock:
            now = time.monotonic()
            for key, (tracker, _, last_used) in list(self.trackers.items()):
                if now - last_used > 30:
                    tracker.close()
                    del self.trackers[key]
            if session not in self.trackers:
                if len(self.trackers) >= 8:
                    raise RuntimeError("All camera sessions are busy. Try again shortly.")
                self.trackers[session] = (
                    mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7),
                    deque(maxlen=5),
                    now,
                )
            tracker, history, _ = self.trackers[session]
            self.trackers[session] = (tracker, history, now)
            hands = tracker.process(rgb).multi_hand_landmarks
            if not hands:
                history.clear()
                return {"points": [], "label": None, "score": None}
            landmarks = hands[0].landmark
            if mode == "signs":
                features = signs.extract_spatio_temporal_features(landmarks, history)
            else:
                features = normalize_landmarks(landmarks)
            result = self.classify(mode, features)
            result["points"] = [[point.x, point.y] for point in landmarks]
            return result

    def reset(self, session):
        with self.lock:
            entry = self.trackers.pop(session, None)
            if entry:
                entry[0].close()


class StudioHandler(BaseHTTPRequestHandler):
    def reply(self, status, content_type, content):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def json(self, status, data):
        self.reply(status, "application/json", json.dumps(data).encode())

    def do_GET(self):
        path = urlsplit(self.path).path
        studio = self.server.studio
        if path in ASSETS:
            filename, content_type = ASSETS[path]
            asset = WEB / filename
            if asset.is_file():
                self.reply(200, content_type, asset.read_bytes())
                return
        elif path == "/api/config":
            self.json(200, {"labels": studio.labels, "signSample": bool(studio.sign_sample)})
            return
        elif path in ("/api/sample/signs", "/api/sample/gestures"):
            try:
                sample = studio.sample(path.rsplit("/", 1)[1])
            except (OSError, ValueError, StopIteration):
                sample = None
            if sample:
                self.json(200, sample)
                return
            self.json(404, {"error": "Sample unavailable. Start the camera to try this mode."})
            return
        elif path == "/sample.mp4" and studio.sign_sample:
            self.reply(200, "video/mp4", studio.sign_sample.read_bytes())
            return
        self.send_error(404)

    def do_POST(self):
        route = LIVE_ROUTE.fullmatch(urlsplit(self.path).path)
        if route is None:
            self.send_error(404)
            return
        if self.headers.get_content_type() != "image/jpeg":
            self.json(415, {"error": "Expected a JPEG camera frame."})
            return
        length = self.headers.get("Content-Length", "")
        if not length.isascii() or not length.isdecimal() or not 0 < int(length) <= 250_000:
            self.json(400, {"error": "Invalid camera frame size."})
            return
        frame = cv2.imdecode(np.frombuffer(self.rfile.read(int(length)), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            self.json(400, {"error": "Could not read the camera frame."})
            return
        try:
            result = self.server.studio.live(*route.groups(), frame)
        except RuntimeError as error:
            self.json(503, {"error": str(error)})
            return
        self.json(200, result)

    def do_DELETE(self):
        route = LIVE_ROUTE.fullmatch(urlsplit(self.path).path)
        if route is None:
            self.send_error(404)
            return
        self.server.studio.reset(route.group(2))
        self.reply(204, "text/plain", b"")

    def log_request(self, code="-", size="-"):
        if not self.path.startswith("/api/live/") or (isinstance(code, int) and code >= 400):
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), StudioHandler) as server:
        server.studio = Studio(args.project_root)
        print(f"Signform Studio is ready at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
