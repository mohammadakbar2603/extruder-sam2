"""Tests for extruder.dl1 (notebook 04), on synthetic data only.

    PYTHONPATH=src python -m pytest tests/test_dl1.py
"""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from extruder import dl0, dl1


# ------------------------------------------------------------------ helpers
def rect_mask(h, w, size=360, at=(100, 150)):
    m = np.zeros((size, size), bool)
    y, x = at
    m[y:y + h, x:x + w] = True
    return m


def rotation_scale(mm_per_px, degrees):
    a = np.deg2rad(degrees)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.hstack([mm_per_px * r, [[-150.0], [200.0]]])


def clips_4x5():
    return [f"{s}_{i}" for s in ("901", "902", "903", "904") for i in range(1, 6)]


def lab_table(clips, rng):
    rows = []
    for c in clips:
        rows.append(dict(clip=c, setting=c.split("_")[0],
                         lab_diameter_mean=9 + rng.normal(0, 0.3), lab_diameter_sd=0.5, lab_diameter_se=0.16,
                         lab_length_mean=30 + rng.normal(0, 5), lab_length_sd=4.0, lab_length_se=1.3))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ crops
def test_crop_is_drawn_at_4_px_per_mm_whatever_the_camera_scale_and_rotation():
    # 20 x 6 camera pixels at 0.5 mm/px = 10 mm x 3 mm -> 40 x 12 px in the crop
    img, touches = dl1.outline_crop(rect_mask(6, 20), rotation_scale(0.5, 30))
    ys, xs = np.nonzero(img)
    assert img.shape == (224, 224) and img.dtype == np.uint8
    assert abs((xs.max() - xs.min() + 1) - 40) <= 1
    assert abs((ys.max() - ys.min() + 1) - 12) <= 1
    assert abs(xs.mean() - 111.5) < 1 and abs(ys.mean() - 111.5) < 1
    assert not touches


def test_only_the_largest_part_of_a_mask_is_drawn():
    m = rect_mask(6, 20)
    m[10:12, 10:12] = True                      # a loose speck far away
    img, _ = dl1.outline_crop(m, rotation_scale(0.5, 0))
    assert img.sum() == dl1.outline_crop(rect_mask(6, 20), rotation_scale(0.5, 0))[0].sum()


def test_a_piece_longer_than_the_crop_touches_its_border():
    _, touches = dl1.outline_crop(rect_mask(6, 150), rotation_scale(0.5, 0))   # 75 mm > 56 mm
    assert touches


def test_model_input_is_three_channel_imagenet_normalised():
    x = dl1.to_model_input(np.full((2, 224, 224), 255, np.uint8))
    assert x.shape == (2, 3, 224, 224) and x.dtype == np.float32
    assert np.allclose(x[0, :, 0, 0], (1 - np.array(dl1.IMAGENET_MEAN)) / np.array(dl1.IMAGENET_STD))


# ------------------------------------------------------------------ which pieces
def pieces_table():
    return pd.DataFrame(dict(
        video=["901_1"] * 4 + ["901_2"] * 2, clip=["901_1"] * 4 + ["901_2"] * 2, setting="901",
        cut=[1, 2, 3, 4, 1, 2], key=["red", "red", "red", "blue", "red", "red"], frame=[10, 10, 30, 12, 5, 9],
        used=[True, True, True, True, True, False], length_mm=20.0, length_ratio=1.0, length_ratio_p95=1.0,
        mask_file=[f"/elsewhere/results/901_1/masks/m{i}.png" for i in range(4)]
        + [f"/elsewhere/results/901_2/masks/m{i}.png" for i in range(2)]))


def test_a_mask_frame_used_by_an_earlier_cut_is_a_repeat():
    p = dl1.mark_repeats(pieces_table())
    assert p["repeat"].tolist() == [False, True, False, False, False, False]


def test_piece_set_keeps_good_non_repeated_masks_of_one_type():
    spec = dict(checks=True, ratio=None, min_ratio=None)
    s = dl1.piece_set(dl1.mark_repeats(pieces_table()), spec, "red", ["901_1"])
    assert s["cut"].tolist() == [1, 3]


def test_piece_set_refuses_a_clip_with_fewer_than_two_pieces():
    spec = dict(checks=True, ratio=None, min_ratio=None)
    with pytest.raises(ValueError, match="901_2"):
        dl1.piece_set(dl1.mark_repeats(pieces_table()), spec, "red", ["901_1", "901_2"])


def test_mask_files_are_found_in_this_computers_results_folder(tmp_path):
    p = dl1.local_mask_path(tmp_path, "/homes/someone/results/901_1/masks/000123_red.png")
    assert p == tmp_path / "901_1" / "masks" / "000123_red.png"


# ------------------------------------------------------------------ features, cached
def write_pieces(tmp_path, n_per_clip=3, clips=("901_1", "902_1")):
    rows = []
    for c in clips:
        (tmp_path / c / "masks").mkdir(parents=True)
        for i in range(n_per_clip):
            f = tmp_path / c / "masks" / f"{i:06d}_red.png"
            Image.fromarray((rect_mask(6, 10 + 4 * i) * 255).astype(np.uint8)).save(f)
            rows.append(dict(video=c, clip=c, setting=c[:3], cut=i, key="red", frame=i, mask_file=f"/old/{c}/masks/{f.name}"))
    return pd.DataFrame(rows)


class CountingEncoder:
    """A stand-in for DINOv2: the number of white pixels, repeated 768 times."""
    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return np.repeat((x[:, 0] > 0).reshape(len(x), -1).sum(1, keepdims=True).astype(np.float32), dl1.DIM, 1)


def test_features_are_reused_until_an_input_changes(tmp_path):
    pset = write_pieces(tmp_path)
    rulers = {c: rotation_scale(0.5, 0) for c in ("901_1", "902_1")}
    enc = CountingEncoder()
    idx, f = dl1.piece_features(pset, tmp_path, rulers, tmp_path / "cache", encoder=enc, log=lambda s: None)
    assert f.shape == (6, dl1.DIM) and enc.calls > 0
    assert f[0, 0] < f[1, 0] < f[2, 0]              # longer piece, more white pixels
    calls = enc.calls
    dl1.piece_features(pset, tmp_path, rulers, tmp_path / "cache", encoder=enc, log=lambda s: None)
    assert enc.calls == calls                        # re-used
    rulers["901_1"] = rotation_scale(0.4, 0)
    dl1.piece_features(pset, tmp_path, rulers, tmp_path / "cache", encoder=enc, log=lambda s: None)
    assert enc.calls > calls                         # a new ruler, new crops


def test_clip_features_are_the_mean_then_the_sd_of_the_pieces():
    f = np.array([[1.0, 2.0], [3.0, 6.0], [10.0, 10.0], [12.0, 10.0]])
    names, X = dl1.clip_features(f, ["a", "a", "b", "b"])
    assert names == ["a", "b"]
    assert np.allclose(X[0], [2, 4, np.sqrt(2), np.sqrt(8)])


def test_clip_features_refuse_a_clip_with_one_piece():
    with pytest.raises(ValueError, match="b"):
        dl1.clip_features(np.ones((3, 2)), ["a", "a", "b"])


# ------------------------------------------------------------------ the model and the folds
def test_ridge_on_pca_scores_recovers_a_linear_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 6))
    y = X @ np.array([1.0, -2.0, 0.5, 0, 0, 0]) + 5
    model = dl1.ZPCARidge(k=6, alpha=1e-6).fit(X[:20], y[:20])
    assert np.allclose(model.predict(X[20:]), y[20:], atol=1e-3)


def test_leave_one_setting_out_tests_each_setting_once():
    folds = dl1.outer_folds(clips_4x5(), "leave one setting out")
    assert [name for name, _, _ in folds] == ["901", "902", "903", "904"]
    for name, train, test in folds:
        assert {c[:3] for c in test} == {name} and name not in {c[:3] for c in train}


def test_leave_one_clip_out_tests_each_clip_once():
    folds = dl1.outer_folds(clips_4x5(), "leave one clip out")
    assert sorted(t[0] for _, _, t in folds) == sorted(clips_4x5())


def test_b0_predicts_the_training_average():
    y = {c: float(i) for i, c in enumerate(clips_4x5())}
    pred = dl1.predict_b0(y, clips_4x5(), "leave one setting out")
    train_901 = [y[c] for c in clips_4x5() if not c.startswith("901")]
    assert pred["901_3"] == pytest.approx(np.mean(train_901))


def test_the_length_rule_is_exact_when_the_rope_speed_is_constant():
    rate = {c: dl1.cut_rate_hz({"901": 450, "902": 450, "903": 1005, "904": 750}[c[:3]]) for c in clips_4x5()}
    y = {c: 600.0 / rate[c] for c in clips_4x5()}         # 600 mm/s rope speed everywhere
    pred = dl1.predict_length_rule(y, rate, clips_4x5(), "leave one setting out")
    assert all(pred[c] == pytest.approx(y[c]) for c in clips_4x5())


def test_dl1_never_sees_the_labels_of_the_setting_it_predicts():
    rng = np.random.default_rng(1)
    clips = clips_4x5()
    F = {c: rng.normal(size=12) for c in clips}
    y = {c: 9 + F[c][0] for c in clips}
    pred, choices = dl1.predict_dl1(F, y, clips, "leave one setting out")
    y2 = {c: (v + 100 if c.startswith("903") else v) for c, v in y.items()}    # change only 903's labels
    pred2, _ = dl1.predict_dl1(F, y2, clips, "leave one setting out")
    assert all(pred[c] == pytest.approx(pred2[c]) for c in clips if c.startswith("903"))
    assert [r["fold"] for r in choices] == ["901", "902", "903", "904"]
    assert {"k", "alpha", "inner_MAE", "n_train"} <= set(choices[0])


def test_knife_speed_is_read_per_clip_from_both_sheet_layouts(tmp_path):
    f = tmp_path / "lab.xlsx"
    pd.DataFrame({"Sl. No.": ["901_1_1", "901_1_2", "903_2_1"], "Knife Speed, rpm": [450, 450, 1005]}).to_excel(
        f, sheet_name="new", index=False)
    with pd.ExcelWriter(f, mode="a") as w:
        pd.DataFrame({"Sl. No.": ["901_1", "901_1"], "Knife Speed, rpm": [450, None]}).to_excel(w, sheet_name="old", index=False)
    assert dl1.knife_rpm(f, "new") == {"901_1": 450.0, "903_2": 1005.0}
    assert dl1.knife_rpm(f, "old") == {"901_1": 450.0}


def test_knife_speed_that_changes_within_a_clip_is_refused(tmp_path):
    f = tmp_path / "lab.xlsx"
    pd.DataFrame({"Sl. No.": ["901_1_1", "901_1_2"], "Knife Speed, rpm": [450, 500]}).to_excel(f, index=False)
    with pytest.raises(ValueError, match="901_1"):
        dl1.knife_rpm(f, 0)


# ------------------------------------------------------------------ result tables
def test_prediction_rows_fit_dl0s_error_table():
    rng = np.random.default_rng(2)
    clips = clips_4x5()
    labels = lab_table(clips, rng)
    y = dict(zip(labels["clip"], labels["lab_diameter_mean"]))
    pred = dl1.predict_b0(y, clips, "leave one setting out")
    rows = dl1.prediction_rows(dl1.B0, "leave one setting out", "good masks", "red", "diameter", pred, labels)
    assert {"method", "split", "selection", "fold", "key", "target", "clip", "setting", "video", "video_sd", "lab",
            "lab_sd", "lab_se", "error"} <= set(rows)
    assert rows.loc[rows["clip"].eq("902_1"), "fold"].item() == "902"
    met = dl0.metrics(rows)
    assert met["MAE"].item() == pytest.approx(rows["error"].abs().mean())


def test_versus_calls_a_method_better_only_when_the_whole_interval_is_below_zero():
    clips = clips_4x5()
    base = dict(split="leave one setting out", selection="good masks", key="red", target="length", fold="")
    rows = []
    for i, c in enumerate(clips):
        rows.append(dict(base, method=dl1.DL1, clip=c, error=0.1 * (-1) ** i))
        rows.append(dict(base, method=dl1.B0, clip=c, error=5.0 * (-1) ** i))
        rows.append(dict(base, method=dl1.RULE, clip=c, error=0.1 * (-1) ** (i + 1)))
    vs = dl1.versus(pd.DataFrame(rows), against=(dl1.B0, dl1.RULE))
    assert vs.set_index("against").loc[dl1.B0, "DL1_better"]
    assert not vs.set_index("against").loc[dl1.RULE, "DL1_better"]


# ------------------------------------------------------------------ DINOv2 files
def test_dinov2_weights_with_another_checksum_are_refused(tmp_path):
    code = tmp_path / f"dinov2-{dl1.DINOV2_COMMIT}"
    code.mkdir()
    (code / "hubconf.py").write_text("")
    (tmp_path / dl1.WEIGHTS_NAME).write_bytes(b"not the real weights")
    with pytest.raises(RuntimeError, match="SHA-256"):
        dl1.ensure_dinov2(tmp_path, log=lambda s: None)


# ------------------------------------------------------------------ figures
def test_the_crop_sheet_draws_pieces_of_every_setting(tmp_path):
    pset = write_pieces(tmp_path)
    rulers = {c: rotation_scale(0.5, 0) for c in ("901_1", "902_1")}
    fig = dl1.plot_crops(pset, tmp_path, rulers, n_per_setting=2, path=tmp_path / "crops.png")
    assert (tmp_path / "crops.png").exists()
    assert sum(1 for a in fig.axes if a.images) == 4


def test_the_mae_chart_has_one_bar_per_method_and_target(tmp_path):
    met = pd.DataFrame([dict(method=m, split="leave one setting out", selection="good masks", key="red", target=t,
                             MAE=1.0, MAE_CI_low=0.5, MAE_CI_high=1.5, noise_floor=0.2)
                        for m in (dl1.B0, dl1.DL1) for t in ("diameter", "length")]
                       + [dict(method=dl1.RULE, split="leave one setting out", selection="good masks", key="red",
                               target="length", MAE=1.0, MAE_CI_low=0.5, MAE_CI_high=1.5, noise_floor=0.2)])
    fig = dl1.plot_mae(met, "red", path=tmp_path / "mae.png")
    assert (tmp_path / "mae.png").exists()
    assert [len(a.patches) for a in fig.axes] == [2, 3]
