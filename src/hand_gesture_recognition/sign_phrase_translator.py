import argparse
import csv
import os
import queue
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pyttsx3
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

CLASSES = ["Hello", "Thank You", "I Love You", "Yes", "No", "Help"]
DATA_PATH = "sign_language_dataset.csv"
MODEL_PATH = "sign_phrase_mlp.pth"
PLOT_PATH = "sign_confusion_matrix.png"
FEATURE_DIM = 69


class OfflineTTSWorker:
    def __init__(self, rate=160):
        self.speech_queue = queue.Queue()
        self.is_speaking = False
        self.rate = rate
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def _worker_loop(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        while True:
            text = self.speech_queue.get()
            if text is None:
                break
            self.is_speaking = True
            engine.say(text)
            engine.runAndWait()
            self.is_speaking = False
            self.speech_queue.task_done()

    def speak(self, text):
        if text.strip():
            self.speech_queue.put(text)

    def shutdown(self):
        self.speech_queue.put(None)


def extract_spatio_temporal_features(landmarks, wrist_history):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    wrist = coords[0].copy()

    shifted = coords - wrist
    max_dist = np.max(np.linalg.norm(shifted, axis=1))
    if max_dist > 0:
        shifted /= max_dist
    shape_features = shifted.flatten()

    wrist_history.append(wrist)
    if len(wrist_history) > 1:
        velocity = wrist_history[-1] - wrist_history[0]
    else:
        velocity = np.zeros(3, dtype=np.float32)

    return np.concatenate([shape_features, wrist, velocity])


class SignLanguageMLP(nn.Module):
    def __init__(self, input_dim=FEATURE_DIM, num_classes=len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def collect_data():
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0)
    wrist_history = deque(maxlen=5)

    file_exists = os.path.isfile(DATA_PATH)
    with open(DATA_PATH, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["label"] + [f"f_{i}" for i in range(FEATURE_DIM)])

        with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)

                key = cv2.waitKey(10) & 0xFF
                if key == ord("q"):
                    break

                if res.multi_hand_landmarks:
                    hand_lms = res.multi_hand_landmarks[0]
                    mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                    features = extract_spatio_temporal_features(hand_lms.landmark, wrist_history)

                    if ord("0") <= key <= ord("5"):
                        label_idx = key - ord("0")
                        writer.writerow([label_idx] + features.tolist())
                        cv2.putText(
                            frame,
                            f"Recorded: {CLASSES[label_idx]}",
                            (20, 85),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2,
                        )
                else:
                    wrist_history.clear()

                legend = "Hold 0:Hello 1:ThankYou 2:ILoveYou 3:Yes 4:No 5:Help | Q:Quit"
                cv2.putText(frame, legend, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                cv2.imshow("Sign Language Data Collector", frame)

    cap.release()
    cv2.destroyAllWindows()


def train_model(model_path=MODEL_PATH):
    data = np.loadtxt(DATA_PATH, delimiter=",", skiprows=1, dtype=np.float32)
    y = data[:, 0].astype(np.int64)
    X = data[:, 1:]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = SignLanguageMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    X_tr_t = torch.tensor(X_train)
    y_tr_t = torch.tensor(y_train)

    model.train()
    for _ in range(100):
        optimizer.zero_grad()
        out = model(X_tr_t)
        loss = criterion(out, y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test)).argmax(dim=1).numpy()

    print("\n--- Sign Language Classification Report ---")
    print(classification_report(y_test, preds, target_names=CLASSES))

    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(cmap="Blues", xticks_rotation=25)
    plt.title("Sign Language Recognition - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300)
    torch.save(model.state_dict(), model_path)
    print("Saved trained weights and evaluation matrix.")


def video_features(path):
    """Use the webcam preprocessing on one trimmed, isolated sign recording."""
    cap = cv2.VideoCapture(str(path))
    history = deque(maxlen=5)
    detected = []
    frame_count = 0
    try:
        with mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                if result.multi_hand_landmarks:
                    features = extract_spatio_temporal_features(
                        result.multi_hand_landmarks[0].landmark, history
                    )
                    detected.append((frame_count, features))
                else:
                    history.clear()
                frame_count += 1
    finally:
        cap.release()
    return sample_sign_frames(detected, frame_count)


def sample_sign_frames(detected, frame_count):
    # Keep the middle of the recording to discard setup and hand lowering.
    middle = [x for i, x in detected if 0.2 * frame_count <= i < 0.8 * frame_count]
    if not middle:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)
    indices = np.linspace(0, len(middle) - 1, 16).round().astype(int)
    return np.asarray(middle)[indices]


def clip_probabilities(model, clips):
    """Return one probability distribution per clip by pooling its frame predictions."""
    with torch.inference_mode():
        batch = torch.from_numpy(np.stack(clips))
        logits = model(batch.flatten(0, 1))
        return logits.softmax(dim=1).reshape(len(clips), batch.shape[1], len(CLASSES)).mean(dim=1)


def cached_training_features(path):
    # Version the cache when the landmark or clip sampling convention changes.
    cache = path.with_suffix(".hands69-v1.npy")
    if cache.exists() and cache.stat().st_mtime_ns >= path.stat().st_mtime_ns:
        return np.load(cache, allow_pickle=False)
    features = video_features(path)
    with NamedTemporaryFile(dir=cache.parent, delete=False, suffix=".tmp") as out:
        np.save(out, features, allow_pickle=False)
    Path(out.name).replace(cache)
    return features


def train_from_manifest(manifest, model_path):
    with manifest.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    partitions = {name: [] for name in ("train", "val", "test")}
    signers = {}
    seen_clips = set()
    for row in rows:
        split, signer = row["split"], row["signer"]
        clip = (manifest.parent / row["clip"]).resolve()
        if clip in seen_clips or signers.setdefault(signer, split) != split:
            raise ValueError(f"Overlapping clip or signer in manifest: {clip.name}")
        if not clip.is_file():
            raise FileNotFoundError(clip)
        seen_clips.add(clip)
        partitions[split].append((clip, CLASSES.index(row["label"])))

    samples = {}
    missed = {}
    for split, entries in partitions.items():
        clips, labels, missed[split] = [], [], []
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = pool.map(cached_training_features, (p for p, _ in entries))
            for (path, label), features in zip(entries, results):
                if len(features):
                    clips.append(features)
                    labels.append(label)
                else:
                    missed[split].append(label)
                    print(f"No usable hand detection: {path.name}", flush=True)
        if set(labels) != set(range(len(CLASSES))):
            raise ValueError(f"{split} needs usable clips for every sign")
        samples[split] = clips, np.array(labels)
        print(f"{split}: detected hands in {len(clips)}/{len(entries)} clips", flush=True)

    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    clips, labels = samples["train"]
    frames = np.concatenate(clips)
    y = np.repeat(labels, len(clips[0]))
    # Include left/right reflections of training examples only.
    mirrored = frames.copy()
    mirrored[:, :63:3] *= -1
    mirrored[:, 63] = 1 - mirrored[:, 63]
    mirrored[:, 66] *= -1
    x_train = torch.from_numpy(np.concatenate((frames, mirrored)))
    y_train = torch.from_numpy(np.tile(y, 2)).long()
    model = SignLanguageMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    val_clips, val_y = samples["val"]
    best_loss = float("inf")
    for _ in range(100):
        model.train()
        for batch in torch.randperm(len(x_train)).split(128):
            optimizer.zero_grad()
            loss = criterion(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        probs = clip_probabilities(model, val_clips)
        val_loss = -probs[np.arange(len(val_y)), val_y].clamp_min(1e-8).log().mean().item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    model.load_state_dict(best_weights)
    torch.save(model.state_dict(), model_path)
    test_clips, test_y = samples["test"]
    pred = clip_probabilities(model, test_clips).argmax(dim=1).numpy()
    # A missed hand is an incorrect clip prediction and counts against recall.
    expected = np.concatenate((test_y, np.asarray(missed["test"], dtype=int)))
    predicted = np.concatenate((pred, np.full(len(missed["test"]), -1, dtype=int)))
    indices = list(range(len(CLASSES)))
    print(classification_report(expected, predicted, labels=indices, target_names=CLASSES, zero_division=0))
    correct = int(np.sum(expected == predicted))
    print(f"Held-out clips: {correct}/{len(expected)} correct ({correct/len(expected):.1%})")
    names = CLASSES
    if missed["test"]:
        indices = indices + [-1]
        names = CLASSES + ["No detection"]
    cm = confusion_matrix(expected, predicted, labels=indices)
    ConfusionMatrixDisplay(cm, display_labels=names).plot(cmap="Blues", xticks_rotation=25)
    plt.title("ASL Citizen - held-out signers (one vote per clip)")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=200)
    plt.close()
    print(f"Saved {model_path} and {PLOT_PATH}")


def load_model(model_path):
    model = SignLanguageMLP()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def predict_sign(model, features):
    if not len(features):
        return "No hand detected in the middle of the recording"
    probabilities = clip_probabilities(model, [features])[0]
    idx = probabilities.argmax().item()
    return f"{CLASSES[idx]} (model score {probabilities[idx].item():.1%})"


def run_live(model_path=MODEL_PATH, camera=0):
    model = load_model(model_path)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"Could not open webcam {camera}. Try --camera 1 or close other camera apps.")

    tts = OfflineTTSWorker()
    auto_speak_word = True

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    wrist_history = deque(maxlen=5)
    phrase_tokens = []
    current_candidate = None
    hold_counter = 0
    last_committed_word = None
    HOLD_REQUIRED = 15
    CONF_THRESHOLD = 0.85
    trial = None
    trial_frames = 0
    trial_status = "R: test one sign"

    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            status_text = "Waiting for sign..."
            if trial is not None:
                trial_frames += 1
            if res.multi_hand_landmarks:
                hand_lms = res.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                features = extract_spatio_temporal_features(hand_lms.landmark, wrist_history)
                if trial is not None:
                    trial.append((trial_frames - 1, features))

                with torch.no_grad():
                    logits = model(torch.tensor(features).unsqueeze(0))
                    probs = torch.softmax(logits, dim=1)[0]
                    conf, idx = torch.max(probs, dim=0)
                    word = CLASSES[idx.item()]
                    confidence = conf.item()

                status_text = f"Detecting: {word} ({confidence * 100:.0f}%)"

                if trial is None and confidence >= CONF_THRESHOLD:
                    if word == current_candidate:
                        hold_counter += 1
                    else:
                        current_candidate = word
                        hold_counter = 1

                    progress = min(hold_counter / HOLD_REQUIRED, 1.0)
                    cv2.rectangle(frame, (20, 70), (220, 90), (60, 60, 60), -1)
                    cv2.rectangle(frame, (20, 70), (20 + int(200 * progress), 90), (0, 255, 0), -1)

                    if hold_counter >= HOLD_REQUIRED and word != last_committed_word:
                        phrase_tokens.append(word)
                        last_committed_word = word
                        hold_counter = 0
                        if auto_speak_word:
                            tts.speak(word)
                else:
                    hold_counter = 0
            else:
                wrist_history.clear()
                hold_counter = 0
                last_committed_word = None

            # Top status & TTS mode indicator
            cv2.putText(frame, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            tts_badge = "Speaking..." if tts.is_speaking else f"Auto-TTS (V): {'ON' if auto_speak_word else 'OFF'}"
            badge_color = (0, 255, 255) if tts.is_speaking else (200, 200, 200)
            cv2.putText(frame, tts_badge, (w - 280, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, badge_color, 2)
            cv2.putText(frame, trial_status, (20, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 0), 2)

            # Bottom subtitle bar
            cv2.rectangle(frame, (0, h - 75), (w, h), (20, 20, 20), -1)
            sentence_str = " ".join(phrase_tokens) if phrase_tokens else "[Sign to build phrase | SPACE: Speak All]"
            text_color = (255, 255, 0) if tts.is_speaking else (255, 255, 255)
            cv2.putText(frame, f"Phrase: {sentence_str}", (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

            cv2.imshow("Sign Phrase Translator (SPACE: Speak | V: Auto-TTS | B: Back | C: Clear | Q: Quit)", frame)
            key = cv2.waitKey(5) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                if trial is None:
                    trial = []
                    trial_frames = 0
                    wrist_history.clear()
                    hold_counter = 0
                    trial_status = "Perform one sign, then press R to score"
                else:
                    trial_status = "Test: " + predict_sign(model, sample_sign_frames(trial, trial_frames))
                    print(trial_status, flush=True)
                    trial = None
            elif key == ord(" ") and phrase_tokens:
                tts.speak(" ".join(phrase_tokens))
            elif key == ord("v"):
                auto_speak_word = not auto_speak_word
            elif key == ord("c"):
                phrase_tokens.clear()
                last_committed_word = None
            elif key == ord("b") and phrase_tokens:
                phrase_tokens.pop()
                last_committed_word = None

    tts.shutdown()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["collect", "train", "live", "video"], required=True)
    parser.add_argument("--dataset", type=Path, help="ASL Citizen manifest.csv for training")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to save or load phrase weights")
    parser.add_argument("--video", type=Path, help="Recording of one complete sign")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index for live mode")
    args = parser.parse_args()

    if args.mode == "collect":
        collect_data()
    elif args.mode == "train":
        if args.dataset:
            train_from_manifest(args.dataset, args.model)
        else:
            train_model(args.model)
    elif args.mode == "live":
        run_live(args.model, args.camera)
    elif args.mode == "video":
        if args.video is None or not args.video.is_file():
            parser.error("--mode video needs --video pointing to a recording of one sign")
        model = load_model(args.model)
        features = video_features(args.video)
        if not len(features):
            raise SystemExit("No hand detected in the middle of this recording. Keep your hand in frame.")
        print("Prediction: " + predict_sign(model, features))
