"""HC18 preparation and shared geometry. Coordinates refer to the original scan unless padded."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "HC18"
OUT = ROOT / "prepared"
PAD = 128
SEED = 42
TARGETS = ["HC", "BPD", "OFD"]
GEOM = ["cx", "cy", "w", "h", "angle"]


def measure(e, spacing):
    """Ramanujan II and short/long full diameters. Angle is in degrees."""
    b, a = sorted(np.asarray(e[2:4], dtype=float) * spacing / 2)
    q = ((a - b) / (a + b)) ** 2
    return np.array([np.pi * (a + b) * (1 + 3 * q / (10 + np.sqrt(4 - 3 * q))), 2 * b, 2 * a])


def fit(points):
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    if len(pts) < 5:
        raise ValueError("Too few ellipse points")
    (x, y), (w, h), angle = cv2.fitEllipse(pts)
    if not np.isfinite([x, y, w, h, angle]).all() or min(w, h) <= 0:
        raise ValueError("Invalid ellipse fit")
    return x, y, w, h, angle


def points(e, task):
    x, y, w, h, angle = e
    if task == "obb":
        return cv2.boxPoints(((x, y), (w, h), angle))
    t = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    s, c = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
    return np.column_stack([w / 2 * np.cos(t), h / 2 * np.sin(t)]) @ [[c, s], [-s, c]] + [x, y]


def padded(im):
    return cv2.copyMakeBorder(im, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)


def metadata(official=False):
    source = "test_set" if official else "training_set"
    df = pd.read_csv(next(DATA.glob(source + "_pixel_size*.csv")))
    df.columns = ["filename", "spacing"] if official else ["filename", "spacing", "HC"]
    df["source"] = source
    assert len(df) == (335 if official else 999) and df.filename.is_unique
    assert np.isfinite(df.spacing).all() and (df.spacing > 0).all()
    assert all((DATA / source / f).is_file() for f in df.filename)
    return df


def split_exams(df):
    def reserve(rows, fraction):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=SEED)
        a, b = next(splitter.split(rows, groups=rows.exam))
        return rows.iloc[a], rows.iloc[b]

    train, reserve_set = reserve(df, 0.2)
    val, test = reserve(reserve_set, 0.5)
    for label, subset in [("train", train), ("val", val), ("test", test)]:
        df.loc[subset.index, "split"] = label
    assert df.groupby("exam").split.nunique().max() == 1


def prepare():
    df = metadata()
    df["exam"] = df.filename.str.split("_").str[0]
    split_exams(df)
    official = metadata(True)
    print("Overlapping filenames:", len(set(df.filename) & set(official.filename)))
    records = []
    OUT.mkdir(exist_ok=True)
    for row in df.itertuples():
        path = DATA / row.source / row.filename
        im = cv2.imread(str(path), 0)
        stroke = cv2.imread(str(path.with_name(path.stem + "_Annotation.png")), 0)
        assert im.shape == stroke.shape
        H, W = im.shape
        mask = (stroke > 127).astype("uint8")
        e = fit(np.column_stack(np.where(mask))[:, ::-1])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        external = fit(max(contours, key=cv2.contourArea))
        measures = measure(e, row.spacing)
        record = dict(zip(GEOM, e))
        record.update(
            width=W,
            height=H,
            sha256=hashlib.sha256(im.tobytes()).hexdigest(),
            HC_fit=measures[0],
            BPD=measures[1],
            OFD=measures[2],
            HC_outer=measure(external, row.spacing)[0],
        )
        dims = np.array([W, H]) + 2 * PAD
        for task in ["obb", "seg"]:
            xy = points(e, task)
            record[task + "_overhang"] = max(0.0, (-xy).max(), (xy - [W, H]).max())
            norm = (xy + PAD) / dims
            assert (norm >= 0).all() and (norm <= 1).all(), path
            label = OUT / task / "labels" / row.split / (path.stem + ".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("0 " + " ".join(f"{v:.8f}" for v in norm.ravel()) + "\n")
            decoded = np.loadtxt(label)[1:].reshape(-1, 2) * dims - PAD
            if task == "obb":
                (x, y), (w, h), a = cv2.minAreaRect(decoded.astype("float32"))
                recovered = x, y, w, h, a
            else:
                recovered = fit(decoded)
            delta = abs(measure(recovered, row.spacing) - measures).max()
            record[task + "_roundtrip_mm"] = delta
            assert delta < 0.1 and np.linalg.norm(np.subtract(e[:2], recovered[:2])) < 0.01
            dest = OUT / task / "images" / row.split / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if task == "obb":
                if not cv2.imwrite(str(dest), padded(im), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"Could not write padded image {dest}")
            elif not dest.exists():
                dest.hardlink_to(OUT / "obb" / "images" / row.split / path.name)
        records.append(record)
    df = pd.concat([df, pd.DataFrame(records)], axis=1)
    assert df.groupby("sha256").split.nunique().max() == 1
    for task in ["obb", "seg"]:
        root = OUT / task
        for split, part in df.groupby("split"):
            assert set(part.filename) == {p.name for p in (root / "images" / split).glob("*.png")}
        (root / "data.yaml").write_text(
            yaml.safe_dump(
                {
                    "path": str(root),
                    "train": "images/train",
                    "val": "images/val",
                    "test": "images/test",
                    "names": {0: "head"},
                }
            )
        )
    df.to_csv(OUT / "manifest.csv", index=False)
    official.to_csv(OUT / "official.csv", index=False)
    print(
        df.groupby("split").agg(
            images=("filename", "size"), exams=("exam", "nunique"), HC=("HC", "mean")
        )
    )
    print(df.filter(regex="overhang|roundtrip").max())
    return df


def manifest():
    return pd.read_csv(OUT / "manifest.csv", dtype={"exam": str})


if __name__ == "__main__":
    prepare()
