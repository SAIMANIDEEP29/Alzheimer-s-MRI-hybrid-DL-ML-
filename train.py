from __future__ import annotations

import argparse
import platform
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import FOREGROUND_MAE, LABELS, SEED, partition, scan, splits, write_csv, write_json
from features import BACKBONES, backbone, extract

CLASSES = np.arange(len(LABELS))
GRID = [
    {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1]},
    {"svc__kernel": ["rbf"], "svc__C": [1.0, 10.0], "svc__gamma": ["scale"]},
]


def svm(x, y, cv, augmented=None, jobs=1):
    pipeline = make_pipeline(StandardScaler(), SVC(class_weight="balanced", cache_size=256))
    if augmented is not None:
        count = len(x)
        cv = [(np.r_[fit, fit + count], validation) for fit, validation in cv]
        x, y = np.concatenate([x, augmented]), np.tile(y, 2)
    search = GridSearchCV(pipeline, GRID, cv=cv, scoring="f1_macro", error_score="raise",
                          n_jobs=jobs, verbose=1)
    search.fit(x, y)
    return search.best_estimator_, float(search.best_score_), search.best_params_


def score(y, predictions):
    return dict(
        accuracy=accuracy_score(y, predictions),
        macro_f1=f1_score(y, predictions, labels=CLASSES, average="macro", zero_division=0),
        confusion_matrix=confusion_matrix(y, predictions, labels=CLASSES).tolist(),
        report=classification_report(y, predictions, labels=CLASSES, target_names=LABELS,
                                     output_dict=True, zero_division=0),
    )


def softmax_head(x, y, device):
    torch.manual_seed(SEED)
    head = torch.nn.Linear(x.shape[1], len(LABELS)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    weight = len(y) / (len(LABELS) * np.bincount(y))
    loss = torch.nn.CrossEntropyLoss(weight=torch.tensor(weight, dtype=torch.float32, device=device))
    train_x, train_y = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
    rng = np.random.default_rng(SEED)
    for _ in range(25):
        order = rng.permutation(len(y))
        for start in range(0, len(order), 128):
            sample = order[start:start + 128]
            optimizer.zero_grad(set_to_none=True)
            loss(head(train_x[sample]), train_y[sample]).backward()
            optimizer.step()
    return head.eval()


def nested_subsets(labels, groups):
    rng = np.random.default_rng(SEED)
    ordered = {}
    for label in CLASSES:
        ordered[label] = rng.permutation(np.unique(groups[labels == label]))
    for fraction in (0.25, 0.5, 0.75):
        selected = set()
        for members in ordered.values():
            selected.update(members[:max(1, round(len(members) * fraction))])
        yield fraction, np.flatnonzero(np.isin(groups, sorted(selected)))


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Auditing images and forming split groups", flush=True)
    rows, audit = scan(args.data, args.patient_csv, args.foreground_mae)
    write_json(args.out / "audit.json", audit)
    y, groups, train, test, cv, split_seed = partition(rows)
    fold = {}
    for index, (_, valid) in enumerate(cv):
        fold.update({int(row): index for row in train[valid]})
    write_csv(args.out / "manifest.csv", [
        dict(row, dhash=f'{row["dhash"]:016x}', partition="train" if i in fold else "test",
             cv_validation_fold=fold.get(i, "")) for i, row in enumerate(rows)
    ])
    run_metadata = dict(
        dataset=args.source, archive_sha256=args.archive_sha256,
        extraction_seed=SEED, split_seed=split_seed, device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        python=platform.python_version(), torch=torch.__version__, sklearn=sklearn.__version__,
        train_counts=dict(Counter(rows[i]["label"] for i in train)),
        test_counts=dict(Counter(rows[i]["label"] for i in test)),
        train_groups=len(set(groups[train])), test_groups=len(set(groups[test])),
        models=list(BACKBONES), batch_size=args.batch_size, svm_jobs=args.jobs, extraction_seconds={},
    )
    write_json(args.out / "run.json", run_metadata)
    results, candidates = [], []

    def evaluate(name, predictions, model=None, validation=None, settings=None, train_indices=train):
        record = dict(name=name, train_images=len(train_indices), test_images=len(test),
                      cv_macro_f1=validation, settings=settings or {}, **score(y[test], predictions))
        write_csv(args.out / f"{name}-predictions.csv", [
            dict(path=rows[i]["path"], actual=LABELS[y[i]], predicted=LABELS[prediction])
            for i, prediction in zip(test, predictions)
        ])
        if model is not None:
            joblib.dump(dict(model=model, **settings), args.out / f"{name}.joblib")
        results.append(record)
        write_json(args.out / "metrics.json", results)
        print(f'{name}: CV={validation}, test macro F1={record["macro_f1"]:.4f}', flush=True)

    def compare(name, arch, matrix, clahe=False, fusion=False, augmented=None):
        print(f"Tuning {name}", flush=True)
        fit, validation, params = svm(matrix[train], y[train], cv, augmented, args.jobs)
        settings = dict(backbone=arch, clahe=clahe, fusion=fusion, svm_params=params,
                        weights=BACKBONES[arch][1].name)
        evaluate(name, fit.predict(matrix[test]), fit, validation, settings)
        candidates.append((validation, name, arch, matrix, settings))
        return fit

    baseline = {}
    for arch in BACKBONES:
        print(f"Extracting {arch} features", flush=True)
        model = backbone(arch, device, args.checkpoints)
        started = time.perf_counter()
        middle, final = extract(model, args.data, rows, device, args.batch_size)
        baseline[arch] = (middle, final)
        elapsed = time.perf_counter() - started
        run_metadata["extraction_seconds"][arch] = round(elapsed, 2)
        write_json(args.out / "run.json", run_metadata)
        print(f"{arch} extraction {elapsed:.1f}s", flush=True)
        compare(arch, arch, final)
        del model

    arch = max(candidates, key=lambda candidate: candidate[0])[2]
    middle, final = baseline[arch]
    model = backbone(arch, device, args.checkpoints)
    train_rows = [rows[i] for i in train]
    try:
        _, contrast = extract(model, args.data, rows, device, args.batch_size, clahe=True)
        compare("clahe", arch, contrast, clahe=True)
        _, augmented = extract(model, args.data, train_rows, device, args.batch_size, augmented=True)
        compare("affine", arch, final, augmented=augmented)
        _, combined = extract(model, args.data, train_rows, device, args.batch_size,
                              clahe=True, augmented=True)
        compare("clahe_affine", arch, contrast, clahe=True, augmented=combined)
    finally:
        del model

    compare("fusion", arch, np.concatenate([middle, final], axis=1), fusion=True)
    head = softmax_head(final[train], y[train], device)
    with torch.inference_mode():
        predictions = head(torch.as_tensor(final[test], device=device)).argmax(1).cpu().numpy()
    torch.save(dict(state_dict={key: value.cpu() for key, value in head.state_dict().items()},
                    backbone=arch, features=final.shape[1]), args.out / "softmax-head.pt")
    evaluate("softmax", predictions, settings=dict(backbone=arch, epochs=25))

    baseline_settings = next(item[4] for item in candidates if item[1] == arch)
    for fraction, subset in nested_subsets(y[train], groups[train]):
        indices = train[subset]
        budget_cv = None
        for seed in range(SEED, SEED + 100):
            try:
                budget_cv = splits(y[indices], groups[indices], 2, seed)
                break
            except ValueError:
                continue
        if budget_cv is None:
            params = {"svc__kernel": "rbf", "svc__C": 1.0, "svc__gamma": "scale"}
            fit = make_pipeline(StandardScaler(), SVC(class_weight="balanced", cache_size=256))
            fit.set_params(**params).fit(final[indices], y[indices])
            validation = None
        else:
            fit, validation, params = svm(final[indices], y[indices], budget_cv, jobs=args.jobs)
        evaluate(f"train_{int(100 * fraction)}pct", fit.predict(final[test]), fit, validation,
                 settings=dict(baseline_settings, svm_params=params, target_group_fraction=fraction,
                               budget_selection="2-fold grouped CV" if budget_cv else "fixed RBF",
                               train_group_count=len(set(groups[indices])),
                               train_class_counts=dict(Counter(rows[i]["label"] for i in indices))),
                 train_indices=indices)

    _, winner, winner_arch, _, _ = max(candidates, key=lambda candidate: candidate[0])
    from shutil import copyfile

    copyfile(args.out / f"{winner}.joblib", args.out / "demo.joblib")
    checkpoint_model = backbone(winner_arch, "cpu", args.checkpoints)
    torch.save(checkpoint_model.state_dict(), args.out / "demo-backbone.pt")
    write_json(args.out / "selection.json", dict(baseline_architecture=arch, demo=winner))
    print(f"Completed. Demo selected by training CV: {winner}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the MRI slice classification experiment")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--archive-sha256")
    parser.add_argument("--patient-csv", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--jobs", default=1, type=int)
    parser.add_argument("--foreground-mae", default=FOREGROUND_MAE, type=float)
    run(parser.parse_args())
