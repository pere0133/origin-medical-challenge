"""Shared HC18 inference, validation and timing. All predictions use batch one."""

from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from hc18 import DATA, GEOM, PAD, TARGETS, fit, measure, padded

PRED_GEOM = ["pred_" + name for name in GEOM]


def predict_one(model, task, row, device, size, threshold=0.01):
    """Use the most confident detection. Ultralytics returns padded-image coordinates."""
    path = DATA / row.source / row.filename
    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    result = model.predict(
        padded(im),
        device=device,
        imgsz=size,
        conf=threshold,
        rect=False,
        verbose=False,
        retina_masks=True,
        max_det=10,
    )[0]
    instances = result.obb if task == "obb" else result.boxes
    out = dict(
        filename=row.filename,
        confidence=0.0,
        status="no detection",
        **dict.fromkeys(PRED_GEOM + [k + "_mm" for k in TARGETS], np.nan),
    )
    if instances is None or not len(instances):
        return out
    i = int(instances.conf.argmax())
    out["confidence"] = float(instances.conf[i])
    if task == "obb":
        x, y, w, h, radians = instances.xywhr[i].cpu().tolist()
        angle = np.degrees(radians)
    else:
        if result.masks is None:
            return dict(out, status="missing mask")
        mask = result.masks.data[i].cpu().numpy().astype("uint8")
        assert mask.shape == (im.shape[0] + 2 * PAD, im.shape[1] + 2 * PAD)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        try:
            x, y, w, h, angle = fit(max(contours, key=cv2.contourArea))
        except (ValueError, cv2.error):
            return dict(out, status="invalid mask")
    e = (x - PAD, y - PAD, w, h, angle)
    if not np.isfinite(e).all() or min(w, h) <= 0:
        return dict(out, status="invalid geometry")
    out.update(zip(PRED_GEOM, e))
    out.update(zip([k + "_mm" for k in TARGETS], measure(e, row.spacing)))
    out["status"] = "ok"
    return out


def predict(weights, task, frame, size, device=0, threshold=0.01):
    assert frame.filename.is_unique and frame.source.nunique() == 1
    model = YOLO(str(weights))
    assert model.task == {"obb": "obb", "seg": "segment"}[task]
    rows = [predict_one(model, task, r, device, size, threshold) for r in frame.itertuples()]
    df = frame.merge(pd.DataFrame(rows), on="filename", validate="one_to_one")
    for name in TARGETS:
        if name in df:
            df[name + "_err"] = df[name + "_mm"] - df[name]
    return df


def metrics(df):
    rows = []
    for name in TARGETS:
        err = df[name + "_err"].dropna()
        rows.append(
            {
                "measure": name,
                "valid": len(err),
                "total": len(df),
                "MAE": err.abs().mean(),
                "bias": err.mean(),
                "P95": err.abs().quantile(0.95),
            }
        )
    return pd.DataFrame(rows).set_index("measure")


def benchmark(weights, task, frame, size, device, n=30):
    model = YOLO(str(weights))
    scans = list(frame.iloc[:n].itertuples())
    for r in scans[:5]:
        predict_one(model, task, r, device, size)
    times = []
    for r in scans:
        if device != "cpu":
            torch.cuda.synchronize()
        start = perf_counter()
        predict_one(model, task, r, device, size)
        if device != "cpu":
            torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
    return {
        "task": task,
        "device": "GPU" if device != "cpu" else "CPU",
        "n": len(times),
        "mean_ms": np.mean(times),
        "median_ms": np.median(times),
        "p95_ms": np.quantile(times, 0.95),
    }


def paired_comparison(obb, seg, seed=42, draws=5000):
    """Bootstrap exam groups while retaining per-scan weighting in the MAE."""
    cols = ["filename", "exam"] + [k + "_err" for k in TARGETS]
    both = (
        obb[cols]
        .merge(seg[cols], on=["filename", "exam"], validate="one_to_one", suffixes=("_obb", "_seg"))
        .dropna()
    )
    if both.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    exams = both.exam.nunique()
    # Each bootstrap replicate draws the original number of exams with replacement.
    sampled = rng.integers(exams, size=(draws, exams))
    rows = []
    for name in TARGETS:
        diff = both[name + "_err_obb"].abs() - both[name + "_err_seg"].abs()
        groups = diff.groupby(both.exam).agg(["sum", "size"])
        boot = groups["sum"].to_numpy()[sampled].sum(axis=1) / groups["size"].to_numpy()[sampled].sum(
            axis=1
        )
        low, high = np.quantile(boot, [0.025, 0.975])
        rows.append(
            {
                "measure": name,
                "scans": len(diff),
                "exams": exams,
                "MAE_delta": diff.mean(),
                "lower95": low,
                "upper95": high,
                "obb_wins": (diff < 0).sum(),
                "seg_wins": (diff > 0).sum(),
            }
        )
    return pd.DataFrame(rows).set_index("measure")
