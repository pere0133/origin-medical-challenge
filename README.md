# Fetal head biometry with YOLO26s

YOLO26s segments the fetal head. OpenCV fits an ellipse to the mask. The scan’s pixel spacing converts its perimeter (HC) and short and long diameters (BPD and OFD) to millimetres. This research prototype withholds measurements when the ellipse is invalid or confidence falls below a fixed cutoff.

**The rule missed its 95% acceptance target.** It retained 92 of 100 held-out HC18 scans. On the separate FETAL_PLANES_DB test set it rejected 92.9% of non-brain images overall, yet accepted 182 of 358 fetal abdomen scans.

| Internal HC18 test set | Valid | HC MAE | BPD MAE | OFD MAE |
|---|---:|---:|---:|---:|
| Before rejection | 100/100 | 1.634 mm | 0.553 mm | 0.892 mm |

HC MAE was 1.646 mm on the 92 accepted scans. The gate leaves their measurements unchanged. On the official set, 308 of 335 scans were accepted.

[100 internal predictions](predictions/heldout_predictions.csv) · [335 official predictions](predictions/official_predictions.csv) · [Daily log](daily-log.md)

This repository starts with a single export commit. Earlier development history was unavailable. The export includes the trained segmentation checkpoint only. The OBB comparison is recorded in [selection.json](model/selection.json).

Keep the files separate because all 335 official filenames recur in the labeled dataset. Refusals have `accepted=0` and blank measurements. Official ground truth is unavailable.

## Run the demo

Use Linux x86-64, Python 3.12 and [uv](https://docs.astral.sh/uv/). Inference uses CUDA when available and falls back to CPU. Training requires CUDA.

Run all commands from the repository root in Bash. Git downloads `model/last.pt` directly. Use a filesystem that supports hard links. Extract both datasets here, keeping the supplied filenames and CSVs unchanged. If they are already extracted beside the clone, use `ln -s ../HC18 ../FETAL_PLANES_ZENODO .` instead.

| Download | Expected layout |
|---|---|
| [HC18 · van den Heuvel et al., 2018](https://zenodo.org/records/1327317) | `HC18/` containing `training_set/`, `test_set/` and both pixel-size CSVs |
| [FETAL_PLANES_DB · Burgos-Artizzu et al., 2020](https://zenodo.org/records/3904280) | `FETAL_PLANES_ZENODO/` containing `Images/` and `FETAL_PLANES_DB_data.csv` |

Both datasets are distributed under CC BY 4.0. Images stay local.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
echo 'b5ef2c6d6aa5e86e4ed8fd0d2d01708d5515b13029ea101714356713eff80b5f  model/last.pt' | sha256sum -c -
python hc18.py
python review.py demo
```

Open `runs/locked/demo.png` to inspect four held-out head scans and a femur. Look at `281_HC.png` for a large error that passed the confidence rule.

## Reproduce the evaluation

```bash
python -m unittest -v
python review.py evaluate
```

The second command executes [Part A](Part_A.ipynb) followed by [Part B](Part_B.ipynb). You can also run them in order using the same Python environment. Part B scores 12,400 scans, so a GPU is recommended. Open `runs/locked/heldout_report.pdf` for agreement and worst cases, then `runs/locked/Part_B.ipynb` for class acceptance, confidence plots and latency. Generated results stay under `runs/locked/`.

- **Part A** groups HC18 by examination prefix (793 training, 106 validation, 100 test). Patient independence cannot be verified. Segmentation had lower validation HC MAE than oriented boxes, 1.766 versus 1.865 mm. Both measured all 106 scans.
- **Part B** uses disjoint patient groups from the supplied split. The validation sweep checks the original selection. Test decisions always use the saved threshold and require a valid ellipse.

The [selection](model/selection.json) and [threshold](model/threshold.json) records preserve the original paths and hashes. The checkpoint is packaged as `model/last.pt`. The code checks its identity, the prepared manifest and the measurement code. Small numerical differences across devices can affect borderline decisions.

## Retrain the comparison separately

After setup and data preparation, run `bash train.sh` with CUDA, curl and sha256sum available. It downloads and verifies pretrained weights, trains segmentation and oriented boxes for 200 epochs each, then evaluates both on validation. Results go to `runs/baseline200/`. The locked evaluation continues to use the submitted checkpoint.

The original runs took 59.5 and 58.1 minutes respectively on an RTX 4090 Laptop GPU. CPU timing used a Ryzen 9 7945HX with eight PyTorch threads.

## AI use

OpenAI Codex assisted with experiment planning, implementation, debugging, evaluation, figures, documentation and repository preparation. ChatGPT assisted with methodology discussions, interpretation and report preparation. Model selection and threshold selection used validation data. The held-out results were reported with the decisions fixed.
