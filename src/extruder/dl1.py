"""DL-1: a frozen image network describes each piece; a small linear model maps a clip to the lab's number.

Plain words
-----------
1. Every chosen mask is redrawn as a 224 x 224 black-and-white picture at exactly 4 px per mm
   (the clip's own ruler from Step 6), centred on the piece. A 10 mm piece is 40 px long in every
   clip, so size in the picture means the same thing everywhere. 224 px = 56 mm.
2. DINOv2 ViT-S/14 (Meta AI, pretrained on 142 million pictures) turns each picture into 768
   numbers. It is FROZEN: never trained here, and it never sees the lab values. The numbers are
   saved and re-used as long as the masks and rulers are unchanged.
3. Per clip: the average and the spread (SD) of its pieces' numbers -> 1536 numbers per clip.
4. The model: standardise the 1536 numbers, keep k PCA summaries, ridge regression (strength alpha)
   to the lab's clip mean. k and alpha are chosen by leaving one TRAINING setting out at a time,
   so the setting being predicted is never seen, not even to choose k and alpha.
5. Splits as in DL-0: leave one setting out (main), leave one clip out (easier, optional).

Yardsticks, on the same clips:
- B0 (training average): always predict the average lab value of the training clips. A learned
  method is only useful if it beats this.
- length rule (length only): a piece is the rope that came out between two knife passes, so
  length = rope speed / cut rate, with cut rate = 3 blades x knife rpm / 60 (from the run sheet)
  and the rope speed learned from the training clips.
- geometric and DL-0 come from dl0.py unchanged.
"""
import hashlib
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon

from . import experiment
from .dl0 import DL0, GEOMETRIC, NO_TRAINING, TARGETS

CROP_PX = 224                 # picture size
CROP_PX_PER_MM = 4.0          # picture scale, the same in every clip
DIM = 768                     # numbers per piece (DINOv2 ViT-S/14: CLS token + mean patch token)
KS = (4, 8, 16)               # PCA summaries tried
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)   # ridge strengths tried
BLADES = 3                    # knife blades passing one die hole per turn
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"   # facebookresearch/dinov2, Apache-2.0
DINOV2_CODE_URL = f"https://github.com/facebookresearch/dinov2/archive/{DINOV2_COMMIT}.zip"
DINOV2_WEIGHTS_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
DINOV2_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
WEIGHTS_NAME = "dinov2_vits14_pretrain.pth"

B0 = "B0 (training average)"
RULE = "length rule"
DL1 = "DL-1 (DINOv2 + ridge)"
METHOD_ORDER = (B0, RULE, GEOMETRIC, DL0, DL1)
SPLITS = ("leave one setting out", "leave one clip out")


def setting_of(clip):
    return str(clip).split("_")[0]


# ------------------------------------------------------------------ which pieces
def local_mask_path(results_dir, mask_file):
    """results_dir/<video>/masks/<file>: mask paths in pieces.csv are written where tracking ran."""
    p = Path(str(mask_file))
    return Path(results_dir) / p.parent.parent.name / "masks" / p.name


def mark_repeats(pieces):
    """repeat = True when an earlier cut of the same clip already used this mask frame (RED or BLUE).

    Sometimes two cut events end up following the same piece; it would count twice.
    """
    p = pieces.copy()
    order = p.sort_values(["clip", "key", "cut"]).index
    p["repeat"] = False
    p.loc[order, "repeat"] = p.loc[order].duplicated(["clip", "key", "frame"], keep="first").to_numpy()
    return p


def piece_set(pieces, spec, key, clips):
    """The `key` masks of `clips` chosen by the selection `spec` (experiment.length_selections), repeats dropped.

    A clip needs at least 2 pieces (DL-1 uses their spread).
    """
    s = pieces[experiment.select_pieces(pieces, spec) & pieces["key"].eq(key) & ~pieces["repeat"]
               & pieces["clip"].isin(list(clips))]
    counts = s["clip"].value_counts()
    thin = sorted(c for c in clips if counts.get(c, 0) < 2)
    if thin:
        raise ValueError(f"{key.upper()} masks: fewer than 2 chosen pieces in clip(s) {thin}")
    return s.sort_values(["clip", "cut"]).reset_index(drop=True)


# ------------------------------------------------------------------ pictures
def largest_component(mask):
    """The largest connected part of a mask (loose specks are noise), as measure.py keeps it."""
    m = np.asarray(mask, bool)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return m.copy()
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def crop_affine(mask, px_to_mm):
    """2 x 3 affine: crop pixels -> picture pixels at CROP_PX_PER_MM, piece centroid in the middle.

    Only the stretch of the ruler is used (its rotation is removed), so the piece keeps the
    direction it has in the video.
    """
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("empty mask")
    _, s, vt = np.linalg.svd(np.asarray(px_to_mm, float)[:, :2])
    lin = CROP_PX_PER_MM * (vt.T @ np.diag(s) @ vt)
    trans = (CROP_PX - 1) / 2.0 - lin @ np.array([xs.mean(), ys.mean()])
    return np.hstack([lin, trans[:, None]])


def outline_crop(mask, px_to_mm):
    """(224 x 224 uint8 picture, touches_border). touches_border: the piece reaches the picture's edge."""
    piece = largest_component(mask)
    warped = cv2.warpAffine(piece.astype(np.float32), crop_affine(piece, px_to_mm), (CROP_PX, CROP_PX),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    img = np.where(warped >= 0.5, np.uint8(255), np.uint8(0))
    touches = bool(img[0].any() or img[-1].any() or img[:, 0].any() or img[:, -1].any())
    return img, touches


def to_model_input(crops):
    """uint8 (B, H, W) pictures -> float32 (B, 3, H, W), grey copied to 3 channels, ImageNet-normalised."""
    x = np.repeat(np.asarray(crops)[..., None], 3, axis=-1).astype(np.float32) / 255.0
    x = (x - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


# ------------------------------------------------------------------ DINOv2
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_dinov2(folder, log=print):
    """DINOv2's code (fixed commit) and weights in `folder`, downloaded the first time (about 90 MB).

    Returns (code folder, weights file). The weights must match the recorded SHA-256.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    code = folder / f"dinov2-{DINOV2_COMMIT}"
    if not (code / "hubconf.py").exists():
        z = folder / f"dinov2-{DINOV2_COMMIT[:7]}.zip"
        log(f"Downloading the DINOv2 code (commit {DINOV2_COMMIT[:7]}) ...")
        urllib.request.urlretrieve(DINOV2_CODE_URL, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(folder)
    weights = folder / WEIGHTS_NAME
    if not weights.exists():
        log("Downloading the DINOv2 ViT-S/14 weights (about 85 MB) ...")
        urllib.request.urlretrieve(DINOV2_WEIGHTS_URL, weights)
    digest = _sha256(weights)
    if digest != DINOV2_SHA256:
        raise RuntimeError(f"{weights}: SHA-256 {digest}, expected {DINOV2_SHA256}. Delete the file and run again.")
    return code, weights


def pick_device(device="auto"):
    import torch
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_dinov2(folder, device="auto", log=print):
    """The frozen DINOv2 ViT-S/14 as a function: model input (B, 3, 224, 224) -> numbers (B, 768)."""
    import torch
    code, weights = ensure_dinov2(folder, log)
    dev = pick_device(device)
    model = torch.hub.load(str(code), "dinov2_vits14", source="local", pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
    model.eval().requires_grad_(False).to(dev)
    log(f"DINOv2 ViT-S/14 loaded on {dev} (frozen)")

    def encode(x):
        with torch.no_grad():
            out = model.forward_features(torch.from_numpy(np.asarray(x)).to(dev))
            f = torch.cat([out["x_norm_clstoken"], out["x_norm_patchtokens"].mean(1)], dim=1)
        return f.float().cpu().numpy()

    return encode


# ------------------------------------------------------------------ the numbers of every piece (cached)
def _inputs_hash(pset, results_dir, rulers, encoder_id):
    h = hashlib.sha256()
    for r in pset[["clip", "key", "cut", "frame", "mask_file"]].itertuples(index=False):
        st = local_mask_path(results_dir, r.mask_file).stat()
        h.update(f"{r.clip}|{r.key}|{r.cut}|{r.frame}|{Path(r.mask_file).name}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    for clip in sorted(set(pset["clip"])):
        h.update(f"{clip}|{np.round(np.asarray(rulers[clip], float), 9).tolist()}\n".encode())
    h.update(f"{encoder_id}|{CROP_PX}|{CROP_PX_PER_MM}".encode())
    return h.hexdigest()


def piece_features(pset, results_dir, rulers, cache_dir, encoder=None, dinov2_dir=None, device="auto",
                   batch=64, log=print):
    """(index, numbers): one row per piece of `pset` (same order) with `touches_border`; numbers (n, 768).

    Saved in cache_dir and re-used while the masks, rulers and encoder are unchanged. `encoder`
    replaces DINOv2 (tests); otherwise DINOv2 is loaded from `dinov2_dir` only if needed.
    """
    pset = pset.reset_index(drop=True)
    cache_dir = Path(cache_dir)
    key = _inputs_hash(pset, results_dir, rulers, "custom" if encoder is not None else f"dinov2-{DINOV2_COMMIT}")
    meta, npz, idx = cache_dir / "features.json", cache_dir / "features.npz", cache_dir / "features_index.csv"
    if meta.exists() and npz.exists() and json.loads(meta.read_text()).get("hash") == key:
        log(f"Re-using the saved DINOv2 numbers of {len(pset)} pieces ({npz})")
        return pd.read_csv(idx, dtype={"clip": str, "setting": str, "video": str}), np.load(npz)["features"]
    encode = encoder if encoder is not None else load_dinov2(dinov2_dir, device, log)
    feats = np.zeros((len(pset), DIM), np.float32)
    touches = np.zeros(len(pset), bool)
    for clip, g in pset.groupby("clip", sort=False):
        rows = g.index.to_numpy()
        for start in range(0, len(rows), batch):
            part = rows[start:start + batch]
            crops = []
            for i in part:
                m = np.asarray(Image.open(local_mask_path(results_dir, pset.at[i, "mask_file"]))) > 0
                img, touches[i] = outline_crop(m, rulers[clip])
                crops.append(img)
            feats[part] = np.asarray(encode(to_model_input(np.stack(crops))), np.float32)
        log(f"  {clip}: {len(rows)} pieces described")
    index = pset.assign(touches_border=touches)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(npz, features=feats)
    index.to_csv(idx, index=False)
    meta.write_text(json.dumps(dict(hash=key, pieces=len(pset), dinov2_commit=DINOV2_COMMIT,
                                    weights_sha256=DINOV2_SHA256, crop_px=CROP_PX, px_per_mm=CROP_PX_PER_MM)))
    return index, feats


def clip_features(features, clips):
    """Per clip (sorted): the pieces' column means, then their column SDs. Returns (clip names, array)."""
    f = np.asarray(features, float)
    clips = np.asarray(list(clips))
    names, rows = [], []
    for c in sorted(set(clips)):
        g = f[clips == c]
        if len(g) < 2:
            raise ValueError(f"clip {c!r} has fewer than 2 pieces, so no spread can be taken")
        names.append(str(c))
        rows.append(np.concatenate([g.mean(0), g.std(0, ddof=1)]))
    return names, np.vstack(rows)


# ------------------------------------------------------------------ the model
class ZPCARidge:
    """Standardise -> k PCA summaries -> ridge regression (strength alpha) to the standardised target."""

    def __init__(self, k, alpha):
        self.k, self.alpha = int(k), float(alpha)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float).ravel()
        if not 1 <= self.k <= min(X.shape[0] - 1, X.shape[1]):
            raise ValueError(f"k = {self.k} is impossible with {X.shape[0]} clips and {X.shape[1]} numbers")
        self.mu_x, self.sd_x = X.mean(0), X.std(0)
        self.sd_x[self.sd_x < 1e-12] = 1.0
        Z = (X - self.mu_x) / self.sd_x
        self.P = np.linalg.svd(Z, full_matrices=False)[2][:self.k].T
        T = Z @ self.P
        self.mu_y, self.sd_y = float(y.mean()), float(y.std()) or 1.0
        self.w = np.linalg.solve(T.T @ T + self.alpha * np.eye(self.k), T.T @ ((y - self.mu_y) / self.sd_y))
        return self

    def predict(self, X):
        return ((np.asarray(X, float) - self.mu_x) / self.sd_x) @ self.P @ self.w * self.sd_y + self.mu_y


def outer_folds(clips, split):
    """[(fold name, training clips, test clips)]: the fold name is the setting (or clip) left out."""
    clips = sorted(clips)
    if split == "leave one setting out":
        return [(s, [c for c in clips if setting_of(c) != s], [c for c in clips if setting_of(c) == s])
                for s in sorted({setting_of(c) for c in clips})]
    if split == "leave one clip out":
        return [(c, [x for x in clips if x != c], [c]) for c in clips]
    raise ValueError(split)


def select_k_alpha(F, y, train, ks=KS, alphas=ALPHAS):
    """(k, alpha, inner MAE): the pair with the lowest error when each training setting is left out in turn.

    Only `train` clips are used. Ties go to the smaller k, then the stronger ridge.
    """
    inner = outer_folds(train, "leave one setting out")
    X = lambda cs: np.vstack([F[c] for c in cs])
    Y = lambda cs: np.array([y[c] for c in cs], float)
    best = None
    for k in ks:
        if any(k > min(len(tr) - 1, len(F[train[0]])) for _, tr, _ in inner):
            continue
        for a in alphas:
            err = np.concatenate([np.abs(ZPCARidge(k, a).fit(X(tr), Y(tr)).predict(X(te)) - Y(te))
                                  for _, tr, te in inner])
            cand = (float(err.mean()), k, -a)
            if best is None or cand < best:
                best = cand
    if best is None:
        raise ValueError("no k fits: too few training clips")
    return best[1], -best[2], best[0]


def predict_dl1(F, y, clips, split):
    """DL-1 prediction of every clip, each from a model fitted (k and alpha chosen too) on its training clips.

    F: clip -> its 1536 numbers; y: clip -> lab value. Returns (predictions, one record per fold).
    """
    pred, choices = {}, []
    for fold, train, test in outer_folds(clips, split):
        k, a, inner = select_k_alpha(F, y, train)
        model = ZPCARidge(k, a).fit(np.vstack([F[c] for c in train]), [y[c] for c in train])
        pred.update(zip(test, map(float, model.predict(np.vstack([F[c] for c in test])))))
        choices.append(dict(split=split, fold=fold, k=k, alpha=a, inner_MAE=inner, n_train=len(train)))
    return pred, choices


def predict_b0(y, clips, split):
    """B0: every test clip gets the average lab value of the training clips."""
    pred = {}
    for _, train, test in outer_folds(clips, split):
        pred.update({c: float(np.mean([y[c] for c in train])) for c in test})
    return pred


def cut_rate_hz(knife_rpm, blades=BLADES):
    """Knife passes over one die hole per second."""
    return blades * float(knife_rpm) / 60.0


def predict_length_rule(y_length, rate_hz, clips, split):
    """length = rope speed / cut rate; rope speed = mean(lab length x cut rate) over the training clips."""
    pred = {}
    for _, train, test in outer_folds(clips, split):
        speed = float(np.mean([y_length[c] * rate_hz[c] for c in train]))
        pred.update({c: speed / rate_hz[c] for c in test})
    return pred


def knife_rpm(path, sheet, clip_column="Sl. No.", knife_column="Knife Speed, rpm"):
    """Knife speed (rpm) per clip from the run sheet; rows named '901_1' or '901_1_7' (piece 7)."""
    df = pd.read_excel(path, sheet_name=sheet)
    out = {}
    for name, rpm in zip(df[clip_column].astype(str).str.strip(), pd.to_numeric(df[knife_column], errors="coerce")):
        m = re.fullmatch(r"(\d+_\d+)(_\d+)?", name)
        if not m or not np.isfinite(rpm):
            continue
        clip = m.group(1)
        if clip in out and out[clip] != float(rpm):
            raise ValueError(f"clip {clip}: knife speed {out[clip]} and {rpm} in the same clip")
        out[clip] = float(rpm)
    return out


# ------------------------------------------------------------------ tables
def prediction_rows(method, split, selection, key, target, pred, labels, n_used=None):
    """One row per predicted clip, in DL-0's layout (so dl0.metrics and the plots work unchanged)."""
    L = labels.set_index("clip")
    rows = []
    for clip, v in sorted(pred.items()):
        lab = float(L.at[clip, f"lab_{target}_mean"])
        rows.append(dict(method=method, split=split, selection=selection,
                         fold=setting_of(clip) if split == "leave one setting out" else clip,
                         key=key, target=target, clip=clip, setting=setting_of(clip), video=float(v), video_sd=np.nan,
                         lab=lab, lab_sd=float(L.at[clip, f"lab_{target}_sd"]),
                         lab_se=float(L.at[clip, f"lab_{target}_se"]),
                         n_used=(n_used or {}).get(clip, np.nan), error=float(v) - lab))
    return pd.DataFrame(rows)


def versus(pred, method=DL1, against=(B0, RULE, GEOMETRIC, DL0), n_boot=2000, seed=0):
    """Is `method` better than each yardstick on the same clips?

    MAE difference (method minus yardstick), 95 % paired bootstrap interval, Wilcoxon p. Better only
    if the MAE is lower AND the whole interval is below 0. The geometric value ("no training") is
    matched on the clip alone; the others also on the split.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for (split, sel, key, t), g in pred[pred["method"] == method].groupby(["split", "selection", "key", "target"],
                                                                          sort=False):
        for y in against:
            ys = pred[(pred["method"] == y) & (pred["selection"] == sel) & (pred["key"] == key) & (pred["target"] == t)]
            if not ys["split"].eq(NO_TRAINING).all():
                ys = ys[ys["split"] == split]
            ref = ys.set_index("clip")["error"]
            ref = ref[~ref.index.duplicated()]
            b = np.abs(ref.reindex(g["clip"]).to_numpy())
            a = np.abs(g["error"].to_numpy())
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            if len(a) < 2:
                continue
            d = a - b
            lo, hi = np.percentile(rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1), [2.5, 97.5])
            p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
            rows.append(dict(split=split, selection=sel, key=key, target=t, against=y, clips=len(a),
                             MAE_DL1=a.mean(), MAE_against=b.mean(), difference=d.mean(), diff_CI_low=lo,
                             diff_CI_high=hi, wilcoxon_p=p, DL1_better=bool(d.mean() < 0 and hi < 0)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def plot_crops(pset, results_dir, rulers, n_per_setting=4, seed=0, path=None):
    """A few pictures per setting, exactly as DINOv2 sees them (224 px = 56 mm)."""
    rng = np.random.default_rng(seed)
    groups = [g.iloc[rng.choice(len(g), min(n_per_setting, len(g)), replace=False)] for _, g in pset.groupby("setting")]
    fig, ax = plt.subplots(len(groups), n_per_setting, figsize=(1.9 * n_per_setting, 2.0 * len(groups) + 0.4),
                           squeeze=False)
    for row, pick in zip(ax, groups):
        for a in row:
            a.axis("off")
        for a, (_, r) in zip(row, pick.iterrows()):
            m = np.asarray(Image.open(local_mask_path(results_dir, r["mask_file"]))) > 0
            a.imshow(outline_crop(m, rulers[r["clip"]])[0], cmap="gray", vmin=0, vmax=255)
            a.set_title(f"{r['clip']} cut {r['cut']}", fontsize=8)
    fig.suptitle("DL-1 input: one picture per piece, 4 px per mm (the whole square is 56 mm)", fontsize=10)
    plt.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=90, bbox_inches="tight")
    return fig


def plot_mae(met, key, split="leave one setting out", path=None):
    """MAE per clip with its 95 % interval, one bar per method, diameter and length side by side."""
    fig, ax = plt.subplots(1, len(TARGETS), figsize=(12, 4))
    for a, t in zip(np.atleast_1d(ax), TARGETS):
        m = met[(met["key"] == key) & (met["target"] == t)
                & (met["split"].eq(split) | met["method"].eq(GEOMETRIC))].copy()
        m["order"] = [METHOD_ORDER.index(x) if x in METHOD_ORDER else 99 for x in m["method"]]
        m = m.sort_values("order").drop_duplicates("method")
        x = np.arange(len(m))
        colours = ["tab:purple" if v == DL1 else "0.6" for v in m["method"]]
        a.bar(x, m["MAE"], color=colours)
        a.errorbar(x, m["MAE"], [m["MAE"] - m["MAE_CI_low"], m["MAE_CI_high"] - m["MAE"]], fmt="none", ecolor="k",
                   capsize=3)
        nf = float(m["noise_floor"].median())
        a.axhline(nf, color="green", ls="--", lw=1.5, label=f"lab noise floor {nf:.2f} mm")
        a.set_xticks(x)
        a.set_xticklabels([v.replace(" (", "\n(") for v in m["method"]], fontsize=8)
        a.set(ylabel="mean absolute error per clip (mm)", title=f"{t.capitalize()} ({key.upper()} masks, {split})")
        a.legend(fontsize=8)
        a.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=90, bbox_inches="tight")
    return fig
