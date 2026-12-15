"""Train the two formulations separately and compare them on HC18 validation."""

import argparse
import json
import shutil
import time

import pandas as pd
import torch

from evaluate import benchmark, metrics, paired_comparison, predict
from hc18 import OUT, ROOT, SEED, manifest

SIZE = 1056
BATCH = 6
EPOCHS = 200
RUN = "baseline200"


def save_milestone(trainer):
    """Ultralytics counts epochs from zero. Use completed epoch numbers on disk."""
    epoch = trainer.epoch + 1
    if epoch < trainer.epochs and (epoch == 10 or epoch % 20 == 0):
        target = trainer.last.parent / f"completed_{epoch:03d}.pt"
        temporary = target.with_suffix(".tmp")
        shutil.copyfile(trainer.last, temporary)
        temporary.replace(target)


def train(task, epochs=EPOCHS, batch=BATCH, size=SIZE):
    from ultralytics import YOLO, __version__

    project = ROOT / "runs" / RUN
    dest = project / task
    if dest.exists():
        raise FileExistsError(f"{dest} already exists. Move it aside before retraining.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the notebook kernel and torch installation.")
    pretrained = ROOT / "weights" / f"yolo26s-{task}.pt"
    model = YOLO(str(pretrained))
    model.add_callback("on_model_save", save_milestone)
    start = time.perf_counter()
    model.train(
        data=str(OUT / task / "data.yaml"),
        project=str(project),
        name=task,
        epochs=epochs,
        imgsz=size,
        batch=batch,
        workers=4,
        device=0,
        seed=SEED,
        optimizer="AdamW",
        lr0=0.001,
        patience=0,
        amp=True,
        plots=False,
        mosaic=0,
        close_mosaic=0,
        translate=0,
        scale=0,
        degrees=0,
        fliplr=0.5,
        flipud=0,
        hsv_h=0,
        hsv_s=0,
        hsv_v=0.1,
        save=True,
        save_period=-1,
        verbose=False,
    )
    if model.trainer.epoch + 1 < epochs:
        raise RuntimeError(f"Training ended before {epochs} epochs")
    info = {
        "task": task,
        "seconds": time.perf_counter() - start,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "ultralytics": __version__,
        "epochs": epochs,
        "size": size,
        "batch": batch,
        "seed": SEED,
    }
    (dest / "training.json").write_text(json.dumps(info, indent=2))
    print(info)


TASKS = ("seg", "obb")
MILESTONES = [10, *range(20, 201, 20)]


def score_task(directory, task, val, epochs, device=0):
    info = json.loads((directory / "training.json").read_text())
    assert info["epochs"] == epochs[-1] and info["task"] == task
    assert set(val.split) == {"val"}
    tables = []
    for epoch in epochs:
        filename = "last.pt" if epoch == info["epochs"] else f"completed_{epoch:03d}.pt"
        weights = directory / "weights" / filename
        print(f"Scoring {task} at epoch {epoch}", flush=True)
        pred = predict(weights, task, val, info["size"], device, 0.01)
        table = metrics(pred).reset_index()
        table.insert(0, "epoch", epoch)
        tables.append(table)
        pd.concat(tables, ignore_index=True).to_csv(directory / "checkpoints.csv", index=False)
    pred.to_csv(directory / "validation.csv", index=False)
    return pred


def score_runs(root, epochs):
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for scoring the 200-epoch comparison")
    torch.set_num_threads(8)
    val = manifest().query("split == 'val'").copy()
    assert len(val) == 106 and val.exam.nunique() == 81
    outputs = {}
    timings = []
    for task in TASKS:
        path = root / task
        history = pd.read_csv(path / "results.csv")
        assert history.epoch.tolist() == list(range(1, epochs[-1] + 1))
        outputs[task] = score_task(path, task, val, epochs)
    pd.concat({t: metrics(df) for t, df in outputs.items()}, names=["task", "measure"]).to_csv(
        root / "validation_metrics.csv"
    )
    paired_comparison(outputs["obb"], outputs["seg"]).to_csv(root / "paired_differences.csv")
    # Keep CPU work confined to the required short timing sample.
    for task in TASKS:
        path = root / task
        size = json.loads((path / "training.json").read_text())["size"]
        for device in (0, "cpu"):
            timings.append(benchmark(path / "weights" / "last.pt", task, val, size, device))
    pd.DataFrame(timings).to_csv(root / "latency.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=[*TASKS, "compare"])
    args = cli.parse_args()
    if args.task == "compare":
        score_runs(ROOT / "runs" / RUN, MILESTONES)
    else:
        train(args.task)
