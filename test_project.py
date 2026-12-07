import numpy as np
import pytest
import torch
from PIL import Image

from data import LABELS, duplicate_groups, fingerprints, partition, scan
from features import embeddings, prepare
from train import score, svm


def test_pixel_hash_ignores_png_container_metadata(tmp_path):
    from PIL.PngImagePlugin import PngInfo

    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    image = Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8))
    image.save(first)
    metadata = PngInfo()
    metadata.add_text("test", "new metadata")
    image.save(second, pnginfo=metadata)
    a, b = fingerprints(first), fingerprints(second)
    assert a[0] != b[0]
    assert a[1:3] == b[1:3]
    assert np.array_equal(a[3], b[3])


def test_near_duplicate_chaining_across_hash_bands():
    values = [0, 15, 255, 2**64 - 1]
    rows = [dict(sha256=str(i), pixel_sha256=f"pixel{i}", dhash=value,
                 thumbnail=np.full((32, 32), 20, dtype=np.int16))
            for i, value in enumerate(values)]
    assert duplicate_groups(rows) == [0, 0, 0, 3]
    rows[2]["thumbnail"][:] = 80
    assert duplicate_groups(rows) == [0, 0, 2, 3]


def test_grouped_split_and_cv_are_disjoint_and_repeatable():
    rows = [dict(label=label, group=f"{label}-{group}")
            for label in LABELS for group in range(25) for _ in range(2)]
    y, groups, train, test, cv, seed = partition(rows)
    assert set(groups[train]).isdisjoint(groups[test])
    assert np.array_equal(partition(rows)[2], train)
    assert partition(rows)[-1] == seed
    for fit, validation in cv:
        assert set(groups[train[fit]]).isdisjoint(groups[train[validation]])
        assert len(np.unique(y[train[validation]])) == len(LABELS)


def test_scan_links_cross_label_patient_images_and_requires_complete_map(tmp_path):
    rng = np.random.default_rng(9)
    lines = ["path,patient_id"]
    for index, label in enumerate(LABELS):
        folder = tmp_path / label
        folder.mkdir()
        Image.fromarray(rng.integers(0, 256, (32, 32), dtype=np.uint8)).save(folder / "slice.png")
        lines.append(f"{label}/slice.png,subject-{max(index - 1, 0)}")
    mapping = tmp_path / "patient.csv"
    mapping.write_text("\n".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="cover every readable image"):
        scan(tmp_path, mapping)
    mapping.write_text("\n".join(lines), encoding="utf-8")
    rows, audit = scan(tmp_path, mapping)
    groups = {row["label"]: row["group"] for row in rows}
    assert groups[LABELS[0]] == groups[LABELS[1]]
    assert len(set(groups.values())) == 3
    assert audit["patient_mapping_supplied"]


def test_train_only_scaler_and_augmentation_cv():
    x = np.repeat(np.arange(4, dtype=float), 6).reshape(-1, 1)
    y = x.ravel().astype(int)
    validation = np.arange(0, len(y), 2)
    fit = np.arange(1, len(y), 2)
    pipeline, cv_score, _ = svm(x, y, [(fit, validation), (validation, fit)], x + 0.1)
    assert np.allclose(pipeline["standardscaler"].mean_, [1.55])
    predictions = pipeline.predict(x)
    assert score(y, predictions)["macro_f1"] > 0.7
    assert 0.0 <= cv_score <= 1.0


def test_preprocessing_and_frozen_feature_shapes(tmp_path):
    from torchvision.models import resnet18

    path = tmp_path / "slice.png"
    Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16)).save(path)
    clean = prepare(path)
    augmented = prepare(path, clahe=True, augmentation_seed=9)
    assert clean.shape == (3, 224, 224)
    assert torch.equal(augmented, prepare(path, clahe=True, augmentation_seed=9))
    assert not torch.equal(clean, augmented)
    torch.set_num_threads(2)
    middle, final = embeddings(resnet18(weights=None).eval(), clean.unsqueeze(0))
    assert middle.shape == (1, 256)
    assert final.shape == (1, 512)
    assert not final.requires_grad
