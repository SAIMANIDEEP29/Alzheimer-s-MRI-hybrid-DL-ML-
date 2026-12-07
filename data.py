from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold

TITLE = "Development of a Hybrid Deep Learning and Machine Learning Model for Alzheimer's MRI Classification"
LABELS = ("NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42
HASH_RADIUS = 4
FOREGROUND_MAE = 8.0


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grayscale(source):
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("L")


def fingerprints(path):
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    image = grayscale(path)
    pixels = hashlib.sha256(f"{image.size}:".encode() + image.tobytes()).hexdigest()
    reduced = np.asarray(image.resize((9, 8), Image.Resampling.BILINEAR))
    dhash = int.from_bytes(np.packbits(reduced[:, 1:] > reduced[:, :-1]).tobytes(), "big")
    thumbnail = np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.int16)
    return file_hash, pixels, dhash, thumbnail


def duplicate_groups(rows, foreground_mae=FOREGROUND_MAE):
    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(first, second):
        first, second = sorted((root(first), root(second)))
        parents[second] = first

    exact = {}
    bands = defaultdict(list)
    thumbnails = np.stack([row["thumbnail"].ravel() for row in rows])
    for index, row in enumerate(rows):
        value = row["dhash"]
        for key in (row["sha256"], row["pixel_sha256"]):
            join(index, exact.setdefault(key, index))
        candidates = set()
        # Five disjoint bands guarantee a shared band at Hamming distance <= 4.
        for offset, width in ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12)):
            bucket = bands[offset, (value >> offset) & ((1 << width) - 1)]
            candidates.update(bucket)
            bucket.append(index)
        matches = [match for match in candidates
                   if (value ^ rows[match]["dhash"]).bit_count() <= HASH_RADIUS]
        if matches:
            earlier = thumbnails[matches]
            current = thumbnails[index]
            foreground = (earlier > 8) | (current > 8)
            error = (np.abs(earlier - current) * foreground).sum(axis=1)
            close = error <= foreground_mae * foreground.sum(axis=1)
            for match in np.asarray(matches)[close]:
                join(index, match)
    return [root(index) for index in range(len(rows))]


def scan(data, patient_csv=None, foreground_mae=FOREGROUND_MAE):
    patients = {}
    if patient_csv:
        with Path(patient_csv).open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                path, patient = row["path"], row["patient_id"].strip()
                if not patient or path in patients:
                    raise ValueError(f"Blank or repeated patient mapping for {path}")
                patients[path] = patient
    rows, unreadable = [], []
    for path in sorted(data.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS or path.parent.name not in LABELS:
            continue
        relative = path.relative_to(data).as_posix()
        try:
            file_hash, pixel_hash, dhash, thumbnail = fingerprints(path)
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
            unreadable.append(relative)
            continue
        rows.append(dict(path=relative, label=path.parent.name, sha256=file_hash,
                         pixel_sha256=pixel_hash, dhash=dhash, thumbnail=thumbnail))
    if set(row["label"] for row in rows) != set(LABELS):
        raise ValueError("Expected readable images in all four label directories")
    if patient_csv and any(row["path"] not in patients for row in rows):
        raise ValueError("Patient mapping must cover every readable image")

    by_pixel = defaultdict(set)
    for row in rows:
        by_pixel[row["pixel_sha256"]].add(row["label"])
    clusters = duplicate_groups(rows, foreground_mae)
    for row in rows:
        del row["thumbnail"]
    conflicts = {cluster for row, cluster in zip(rows, clusters)
                 if len(by_pixel[row["pixel_sha256"]]) > 1}
    retained, discarded, seen = [], [], set()
    for row, cluster in zip(rows, clusters):
        if cluster in conflicts or (not patient_csv and row["pixel_sha256"] in seen):
            discarded.append(dict(row, reason="label conflict cluster" if cluster in conflicts
                                  else "exact pixel duplicate"))
            continue
        retained.append(dict(row, group=str(cluster)))
        seen.add(row["pixel_sha256"])

    if patient_csv:
        linked = defaultdict(set)
        for row in retained:
            linked[patients[row["path"]]].add(row["group"])
        aliases = {row["group"]: row["group"] for row in retained}
        for groups in linked.values():
            roots = set()
            for group in groups:
                while aliases[group] != group:
                    group = aliases[group]
                roots.add(group)
            for group in roots:
                aliases[group] = min(roots)
        for row in retained:
            while aliases[row["group"]] != row["group"]:
                row["group"] = aliases[row["group"]]

    audit = dict(input_counts=dict(Counter(row["label"] for row in rows)),
                 retained_counts=dict(Counter(row["label"] for row in retained)),
                 unreadable=unreadable, discarded=discarded,
                 hash_radius=HASH_RADIUS, foreground_mae_threshold=foreground_mae,
                 patient_mapping_supplied=bool(patient_csv),
                 group_count=len(set(row["group"] for row in retained)),
                 largest_group=max(Counter(row["group"] for row in retained).values(), default=0),
                 independent_patients="requires independently verified mapping" if patient_csv
                 else "unknown; no patient IDs supplied")
    return retained, audit


def splits(y, groups, folds, seed):
    for label in range(len(LABELS)):
        if len(set(groups[y == label])) < folds:
            raise ValueError(f"{LABELS[label]} has too few groups for {folds}-fold stratification")
    candidates = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    indices = np.zeros(len(y))
    result = list(candidates.split(indices, y, groups))
    if any(len(set(y[train])) != len(LABELS) or len(set(y[valid])) != len(LABELS)
           for train, valid in result):
        raise ValueError("Stratification produced a partition without all four classes")
    for train, valid in result:
        assert set(groups[train]).isdisjoint(groups[valid])
    return result


def partition(rows):
    y = np.array([LABELS.index(row["label"]) for row in rows])
    groups = np.array([row["group"] for row in rows])
    # Choose a valid split using labels/group sizes only, before computing features.
    for seed in range(SEED, SEED + 100):
        try:
            train, test = splits(y, groups, 5, seed)[0]
            cv = splits(y[train], groups[train], 3, seed)
        except ValueError:
            continue
        return y, groups, train, test, cv, seed
    raise ValueError("No 80/20 grouped split with complete train/test and CV class coverage")
