import argparse
import csv
import os
import time
from collections import Counter

import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

CLASSES = ["Fist", "Open Palm", "Peace", "Thumbs Up", "Pointing"]
DATA_PATH = "gesture_keypoints.csv"
MODEL_PATH = "gesture_mlp.pth"
PLOT_PATH = "confusion_matrix.png"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def report_device():
    print(f"Using device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")


def normalize_landmarks(landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    wrist = coords[0]
    shifted = coords - wrist
    max_dist = np.max(np.linalg.norm(shifted, axis=1))
    if max_dist > 0:
        shifted /= max_dist
    return shifted.flatten()


class GestureMLP(nn.Module):
    def __init__(self, input_dim=63, num_classes=len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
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

    file_exists = os.path.isfile(DATA_PATH)
    with open(DATA_PATH, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ["label"] + [f"v_{i}" for i in range(63)]
            writer.writerow(header)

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

                    if ord("0") <= key <= ord("4"):
                        label_idx = key - ord("0")
                        features = normalize_landmarks(hand_lms.landmark)
                        writer.writerow([label_idx] + features.tolist())
                        cv2.putText(
                            frame,
                            f"Saved: {CLASSES[label_idx]}",
                            (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0, 0, 255),
                            2,
                        )

                cv2.putText(
                    frame,
                    "Hold keys 0-4 to record samples | Q to quit",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                )
                cv2.imshow("Data Collection Mode", frame)

    cap.release()
    cv2.destroyAllWindows()


def train_model():
    report_device()
    data = np.loadtxt(DATA_PATH, delimiter=",", skiprows=1, dtype=np.float32)
    y = data[:, 0].astype(np.int64)
    X = data[:, 1:]

    class_counts = Counter(y.tolist())
    missing_classes = [
        f"{label} ({CLASSES[label]})"
        for label in range(len(CLASSES))
        if class_counts.get(label, 0) < 2
    ]
    if missing_classes:
        raise ValueError(
            "Training requires at least 2 samples for every gesture. "
            f"Collect more samples for: {', '.join(missing_classes)}. "
            "Use --mode collect and press the corresponding keys."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = GestureMLP().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    X_tr_t = torch.tensor(X_train, device=DEVICE)
    y_tr_t = torch.tensor(y_train, device=DEVICE)

    model.train()
    for _ in range(80):
        optimizer.zero_grad()
        out = model(X_tr_t)
        loss = criterion(out, y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, device=DEVICE)).argmax(dim=1).cpu().numpy()

    print("\n--- Classification Report ---")
    print(classification_report(y_test, preds, target_names=CLASSES))

    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(cmap="Blues")
    plt.title("Hand Gesture Recognition - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved model weights and confusion matrix plot.")


def run_live():
    report_device()
    model = GestureMLP()
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )
    model.to(DEVICE)
    model.eval()

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0)
    prev_time = 0

    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            pred_text = "No Hand Detected"
            if res.multi_hand_landmarks:
                hand_lms = res.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                features = normalize_landmarks(hand_lms.landmark)

                with torch.no_grad():
                    logits = model(
                        torch.tensor(features, device=DEVICE).unsqueeze(0)
                    )
                    probs = torch.softmax(logits, dim=1)[0]
                    conf, idx = torch.max(probs, dim=0)
                    pred_text = f"{CLASSES[idx.item()]} ({conf.item() * 100:.1f}%)"

            curr_time = time.time()
            fps = int(1 / (curr_time - prev_time)) if prev_time else 0
            prev_time = curr_time

            cv2.putText(
                frame,
                f"{pred_text} | {fps} FPS",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Live MLP Gesture Inference", frame)
            if cv2.waitKey(5) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["collect", "train", "live"], required=True)
    args = parser.parse_args()

    if args.mode == "collect":
        collect_data()
    elif args.mode == "train":
        train_model()
    elif args.mode == "live":
        run_live()