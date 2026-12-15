"""Run with python -m unittest -v after preparing HC18."""

import unittest
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

from evaluate import metrics, paired_comparison, predict_one
from hc18 import PAD, ROOT, TARGETS, fit, manifest, measure, metadata, points
from review import export, locked_settings


class TestGeometry(unittest.TestCase):
    def test_circle(self):
        np.testing.assert_allclose(measure((10, 40, 30, 30, 43), 0.2), (6 * np.pi, 6, 6))

    def test_axes_spacing_and_rotation(self):
        for angle in [0, 35, 90, 123]:
            ellipse = (250, 250, 160, 100, angle)
            recovered = fit(points(ellipse, "seg"))
            np.testing.assert_allclose(measure(recovered, 0.5)[1:], (50, 80), atol=0.0001)
            np.testing.assert_allclose(
                measure(recovered, 0.5) * 2, measure(ellipse, 1), atol=0.0001
            )

    def test_manifest(self):
        data = manifest()
        self.assertEqual(len(data), 999)
        self.assertEqual(data.groupby("exam").split.nunique().max(), 1)
        self.assertEqual(data.groupby("sha256").split.nunique().max(), 1)
        self.assertEqual(len(set(metadata(True).filename) & set(data.filename)), 335)
        self.assertLess((data.HC_fit - data.HC).abs().mean(), 0.01)
        for task in ["obb", "seg"]:
            self.assertLess(data[task + "_roundtrip_mm"].max(), 0.1)
            self.assertLess(data[task + "_overhang"].max(), PAD)

    def test_prediction_coordinates(self):
        row = next(manifest().query("split=='val'").itertuples())
        # Both decoders receive coordinates of the same synthetic ellipse on the padded scan.
        boxes = SimpleNamespace(
            conf=torch.tensor([0.4, 0.9]),
            xywhr=torch.tensor([[50, 70, 10, 8, 0], [200 + PAD, 200 + PAD, 160, 100, np.pi / 4]]),
        )

        class Instances:
            conf = boxes.conf
            xywhr = boxes.xywhr

            def __len__(self):
                return len(self.conf)

        mask = np.zeros((row.height + 2 * PAD, row.width + 2 * PAD), dtype="uint8")
        cv2.ellipse(mask, (200 + PAD, 200 + PAD), (80, 50), 45, 0, 360, 1, -1)
        result = SimpleNamespace(
            obb=Instances(),
            boxes=Instances(),
            masks=SimpleNamespace(data=torch.tensor(np.stack([mask * 0, mask]))),
        )
        fake = SimpleNamespace(predict=lambda *args, **kwargs: [result])
        for task in ["obb", "seg"]:
            r = predict_one(fake, task, row, "cpu", 1056)
            self.assertEqual(r["status"], "ok")
            self.assertAlmostEqual(r["confidence"], 0.9, places=5)
            self.assertAlmostEqual(r["pred_cx"], 200, delta=0.1)
            self.assertAlmostEqual(r["pred_cy"], 200, delta=0.1)
            self.assertAlmostEqual(r["pred_angle"] % 90, 45, delta=0.25)
            self.assertAlmostEqual(r["BPD_mm"], 100 * row.spacing, delta=0.1)
            self.assertAlmostEqual(r["OFD_mm"], 160 * row.spacing, delta=0.1)
        result.obb = None
        miss = predict_one(fake, "obb", row, "cpu", 1056)
        self.assertEqual(miss["status"], "no detection")
        self.assertTrue(np.isnan(miss["HC_mm"]))

    def test_paired_evaluation(self):
        frame = manifest().query("split=='val'").copy()
        for k in TARGETS:
            frame[k + "_err"] = -3.0
        other = frame.copy()
        for k in TARGETS:
            other[k + "_err"] = 1.0
            other.loc[other.index[0], k + "_err"] = np.nan
        scores = metrics(other)
        self.assertEqual(scores.loc["HC", "total"], 106)
        self.assertEqual(scores.loc["HC", "valid"], 105)
        d = paired_comparison(frame, other, draws=50)
        np.testing.assert_allclose(d[["MAE_delta", "lower95", "upper95"]], 2)
        self.assertTrue((d.scans == 105).all())


class TestRejection(unittest.TestCase):
    def test_boundary_and_invalid_ellipse(self):
        raw = pd.DataFrame(
            {
                "filename": ["at.png", "below.png", "invalid.png"],
                "status": ["ok", "ok", "missing mask"],
                "confidence": [0.9, np.nextafter(0.9, 0), 1.0],
                "HC_mm": [130.0] * 3,
                "BPD_mm": [40.0] * 3,
                "OFD_mm": [42.0] * 3,
            }
        )
        submitted = export(raw, 0.9)
        self.assertEqual(submitted.accepted.tolist(), [1, 0, 0])
        self.assertEqual(submitted.HC_mm[0], 130)
        self.assertTrue(submitted.filter(like="_mm").iloc[1:].isna().all().all())
        self.assertTrue(raw.HC_mm.notna().all())

    def test_submitted_predictions(self):
        _, policy = locked_settings()
        sources = {
            "heldout": manifest().query("split == 'test'"),
            "official": metadata(True),
        }
        for source, frame in sources.items():
            pred = pd.read_csv(ROOT / "predictions" / f"{source}_predictions.csv")
            self.assertEqual(pred.filename.tolist(), frame.filename.tolist())
            self.assertTrue(pred.accepted.isin([0, 1]).all())
            accepted = pred.accepted.eq(1)
            self.assertTrue(pred.confidence.between(0, 1).all())
            self.assertTrue(pred.loc[accepted, "confidence"].ge(policy["threshold"]).all())
            values = pred[["HC_mm", "BPD_mm", "OFD_mm"]]
            self.assertTrue(values[~accepted].isna().all().all())
            self.assertTrue(np.isfinite(values[accepted]).all().all())
            self.assertTrue((values[accepted] > 0).all().all())


if __name__ == "__main__":
    unittest.main()
