"""Kare dizilerinden UCSD Ped2 deneyini çalıştırır."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from anomaly import describe_motion, fit_normal_model


def clip_dirs(root, prefix):
    return sorted(path for path in root.glob(f"{prefix}[0-9][0-9][0-9]") if path.is_dir())


def numbered_images(folder, extensions):
    images = {}
    for path in folder.iterdir():
        if path.suffix.lower() in extensions and path.stem.isdecimal():
            index = int(path.stem)
            if index in images:
                raise ValueError(f"Aynı kare numarası birden fazla dosyada var: {path}")
            images[index] = path
    return images


def read_gray(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return image


def clip_features(folder):
    frames = numbered_images(folder, {".tif", ".tiff"})
    indices = sorted(frames)
    if len(indices) < 2 or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError(f"Klipte en az iki ardışık TIFF kare olmalı: {folder}")
    previous = cv2.resize(read_gray(frames[indices[0]]), (160, 96))
    features = []
    for index in indices[1:]:
        current = cv2.resize(read_gray(frames[index]), (160, 96))
        features.append(describe_motion(previous, current))
        previous = current
    return indices, np.asarray(features)


def frame_labels(clip, indices):
    masks = numbered_images(clip.with_name(f"{clip.name}_gt"), {".bmp", ".png", ".tif", ".tiff"})
    if masks.keys() != set(indices):
        raise ValueError(f"Kare ve maske numaraları uyuşmuyor: {clip}")
    return [int(np.any(read_gray(masks[index]))) for index in indices[1:]]


def metric_row(clip, rows):
    labels = [row[2] for row in rows]
    scores = [row[3] for row in rows]
    flags = [row[4] for row in rows]
    tn, fp, fn, tp = confusion_matrix(labels, flags, labels=[0, 1]).ravel()
    both_classes = len(set(labels)) == 2
    return [
        clip, len(rows), sum(labels),
        roc_auc_score(labels, scores) if both_classes else "",
        average_precision_score(labels, scores) if both_classes else "",
        tn, fp, fn, tp,
    ]


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def run(root, output, validation_count):
    training_clips = clip_dirs(root / "Train", "Train")
    testing_clips = clip_dirs(root / "Test", "Test")
    if not 0 < validation_count < len(training_clips) or not testing_clips:
        raise ValueError("Train ve Test klasörlerini ve doğrulama klibi sayısını kontrol et.")
    train_clips = training_clips[:-validation_count]
    validation_clips = training_clips[-validation_count:]
    normal = np.concatenate([clip_features(clip)[1] for clip in train_clips])
    validation = np.concatenate([clip_features(clip)[1] for clip in validation_clips])
    model, threshold = fit_normal_model(normal, validation)
    rows = []
    metrics = []
    for clip in testing_clips:
        indices, features = clip_features(clip)
        labels = frame_labels(clip, indices)
        scores = -model.score_samples(features)
        clip_rows = [
            (clip.name, index, label, float(score), int(score > threshold))
            for index, label, score in zip(indices[1:], labels, scores, strict=True)
        ]
        rows.extend(clip_rows)
        metrics.append(metric_row(clip.name, clip_rows))
    total = metric_row("ALL", rows)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "frames.csv", ["clip", "frame", "label", "score", "is_anomaly"], rows)
    write_csv(output / "metrics.csv", ["clip", "frames", "positives", "roc_auc", "ap", "tn", "fp", "fn", "tp"], [*metrics, total])
    splits = [
        (split, clip.name)
        for split, clips in (("train", train_clips), ("validation", validation_clips), ("test", testing_clips))
        for clip in clips
    ]
    write_csv(output / "splits.csv", ["split", "clip"], splits)
    write_csv(output / "threshold.csv", ["threshold"], [[threshold]])
    print(f"{len(testing_clips)} test klibi, {len(rows)} puanlanan kare. Sonuçlar: {output}")
    if total[3] != "":
        print(f"ROC-AUC: {total[3]:.4f} | AP: {total[4]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Train ve Test içeren UCSDped2 klasörü")
    parser.add_argument("output", type=Path)
    parser.add_argument("--validation-clips", type=int, default=4)
    args = parser.parse_args()
    try:
        run(args.dataset, args.output, args.validation_clips)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f"Hata: {exc}\n")
