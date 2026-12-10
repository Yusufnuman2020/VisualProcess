import argparse
import csv
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def describe_motion(previous, current):
    flow = cv2.calcOpticalFlowFarneback(previous, current, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])
    features = []
    for row in np.split(magnitude, 3, axis=0):
        for region in np.split(row, 4, axis=1):
            features.extend((region.mean(), np.percentile(region, 95), np.mean(region > 0.5)))
    return features


def video_features(path):
    capture = cv2.VideoCapture(str(path))
    previous = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Video veya FPS okunamadı: {path}")
        frame_index = 0
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_index += 1
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 96))
            if previous is not None:
                yield frame_index, (frame_index - 1) / fps, describe_motion(previous, gray)
            previous = gray
        if frame_index < 2:
            raise ValueError(f"Video en az iki okunabilir kare içermeli: {path}")
    finally:
        capture.release()


def collect_features(directory):
    paths = sorted(path for path in directory.iterdir() if path.suffix.lower() in VIDEO_EXTENSIONS)
    if not paths:
        raise ValueError(f"Video bulunamadı: {directory}")
    return np.asarray([features for path in paths for _, _, features in video_features(path)])


<<<<<<< HEAD
def fit_normal_model(normal, validation):
    model = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(normal)
    threshold = float(np.quantile(-model.score_samples(validation), 0.99))
    return model, threshold


=======
>>>>>>> 71e288cf32a458256ae861fbbf76527c22694957
def train(args):
    if args.train_dir.resolve() == args.validation_dir.resolve():
        raise ValueError("Eğitim ve doğrulama klasörleri ayrı olmalı.")
    normal = collect_features(args.train_dir)
    validation = collect_features(args.validation_dir)
<<<<<<< HEAD
    model, threshold = fit_normal_model(normal, validation)
=======
    model = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(normal)
    threshold = float(np.quantile(-model.score_samples(validation), 0.99))
>>>>>>> 71e288cf32a458256ae861fbbf76527c22694957
    joblib.dump({"model": model, "threshold": threshold}, args.model)
    print(f"Eğitim: {len(normal)} kare | Doğrulama: {len(validation)} kare | Eşik: {threshold:.4f}")


def score(args):
    if args.output.resolve() in {args.video.resolve(), args.model.resolve()}:
        raise ValueError("Çıktı yolu video ve model yolundan farklı olmalı.")
    bundle = joblib.load(args.model)
    indices, times, features = zip(*video_features(args.video))
    scores = -bundle["model"].score_samples(features)
    flags = scores > bundle["threshold"]
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "time_seconds", "score", "is_anomaly"])
        writer.writerow([1, 0, "", ""])
        writer.writerows((i, f"{t:.6f}", float(s), int(f)) for i, t, s, f in zip(indices, times, scores, flags))
    print(f"{len(flags)} kare puanlandı, {flags.sum()} kare anomali adayı. Çıktı: {args.output}")


def evaluate(args):
    with args.labels.open(newline="", encoding="utf-8-sig") as stream:
        truth = {int(row["frame"]): int(row["label"]) for row in csv.DictReader(stream)}
    with args.scores.open(newline="", encoding="utf-8-sig") as stream:
        predictions = {int(row["frame"]): float(row["score"]) for row in csv.DictReader(stream) if row["score"]}
    missing = predictions.keys() - truth.keys()
    if missing:
        raise ValueError(f"{len(missing)} puanlanan kare için etiket eksik.")
    labels = [truth[index] for index in predictions]
    if set(labels) != {0, 1}:
        raise ValueError("Puanlanan karelerin etiketleri 0 ve 1 değerlerinin ikisini de içermeli.")
    scores = list(predictions.values())
    print(f"Kare sayısı: {len(labels)} | ROC-AUC: {roc_auc_score(labels, scores):.4f} | AP: {average_precision_score(labels, scores):.4f}")


def main():
    parser = argparse.ArgumentParser(description="Sabit kamera videosunda kare düzeyinde anomali tespiti")
    commands = parser.add_subparsers(required=True)

    training = commands.add_parser("train")
    training.add_argument("train_dir", type=Path)
    training.add_argument("validation_dir", type=Path)
    training.add_argument("model", type=Path)
    training.set_defaults(run=train)

    scoring = commands.add_parser("score")
    scoring.add_argument("video", type=Path)
    scoring.add_argument("model", type=Path)
    scoring.add_argument("output", type=Path)
    scoring.set_defaults(run=score)

    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("scores", type=Path)
    evaluation.add_argument("labels", type=Path)
    evaluation.set_defaults(run=evaluate)

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
