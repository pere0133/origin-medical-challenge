"""Run the five-image demo or reproduce the two notebooks without training."""

import argparse
import hashlib
import json

import nbformat
import pandas as pd
import torch
from nbclient import NotebookClient
from ultralytics import YOLO

from evaluate import predict_one
from hc18 import PAD, ROOT, TARGETS, manifest

MODEL = ROOT / "model"
WEIGHTS = MODEL / "last.pt"
OUT = ROOT / "runs" / "locked"
PLANES = ROOT / "FETAL_PLANES_ZENODO"
DEVICE = 0 if torch.cuda.is_available() else "cpu"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_settings():
    lock = json.loads((MODEL / "selection.json").read_text())
    policy = json.loads((MODEL / "threshold.json").read_text())
    if sha(MODEL / "selection.json") != policy["part_a_sha256"]:
        raise ValueError("The cutoff belongs to a different model selection.")
    if (lock["task"], lock["epoch"], lock["padding_px"]) != ("seg", 200, PAD):
        raise ValueError("Unexpected model or preprocessing.")
    # The original selection also records historical training logs, which are not runtime inputs.
    for name, digest in lock["sha256"].items():
        if name == lock["weights"]:
            path = WEIGHTS
        elif name.startswith("runs/"):
            continue
        else:
            path = ROOT / name
        if sha(path) != digest:
            raise ValueError(f"Changed input: {path}")
    if sha(WEIGHTS) != policy["checkpoint_sha256"]:
        raise ValueError("The cutoff belongs to a different checkpoint.")
    return lock, policy


def accept(status, confidence, threshold):
    return (status == "ok") & (confidence >= threshold)


def export(frame, threshold):
    columns = [name + "_mm" for name in TARGETS]
    result = frame[["filename", *columns, "confidence"]].copy()
    keep = accept(frame.status, frame.confidence, threshold)
    result["accepted"] = keep.astype(int)
    result.loc[~keep, columns] = float("nan")
    return result


def demo():
    import matplotlib.pyplot as plt

    from figures import overlays

    lock, policy = locked_settings()
    model = YOLO(str(WEIGHTS))
    names = ["010_2HC.png", "029_HC.png", "002_HC.png", "281_HC.png"]
    heads = manifest().query("split == 'test'").set_index("filename").loc[names].reset_index()
    femur = {"filename": "Patient00627_Plane5_1_of_1.png", "source": str(PLANES / "Images")}
    cases = pd.concat([heads, pd.DataFrame([femur])], ignore_index=True)
    raw = pd.DataFrame(
        [
            predict_one(model, "seg", row, DEVICE, lock["size"], lock["threshold"])
            for row in cases.itertuples()
        ]
    )
    decisions = export(raw, policy["threshold"])
    print(decisions.round(5).to_string(index=False))
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), layout="constrained")
    overlays(cases.merge(raw, on="filename"), axes=axes.flat[:5])
    for ax, row in zip(axes.flat, decisions.itertuples()):
        label = f"HC {row.HC_mm:.1f} mm" if row.accepted else "Refused"
        ax.set_title(f"{row.filename}  ·  {label}", fontsize=10)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0,
        0.5,
        "Cyan — annotation\nAmber — predicted ellipse before rejection\n\n"
        "281_HC.png has the largest HC error.\nThe final scan is a femur.",
        va="center",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "demo.png", dpi=160)
    plt.close(fig)
    print("Saved runs/locked/demo.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["demo", "evaluate"])
    args = parser.parse_args()
    torch.set_num_threads(8)
    if args.action == "demo":
        demo()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        for part in ("Part_A", "Part_B"):
            print(f"Running {part} on {DEVICE} ...", flush=True)
            book = nbformat.read(ROOT / f"{part}.ipynb", as_version=4)
            NotebookClient(book, kernel_name="python3", timeout=None).execute(cwd=str(ROOT))
            nbformat.write(book, OUT / f"{part}.ipynb")
        print("Results and executed notebooks are in runs/locked/")
