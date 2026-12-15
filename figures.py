"""Figures used for technical review in the Part A notebook."""

import cv2
import matplotlib.pyplot as plt
import numpy as np

from evaluate import PRED_GEOM
from hc18 import DATA, GEOM, TARGETS, points


def limits_of_agreement(df, name):
    errors = df[name + "_err"].dropna()
    bias = errors.mean()
    span = 1.96 * errors.std(ddof=1)
    return bias - span, bias + span


def agreement(df, name, ax):
    """Bland–Altman comparison in millimetres for one measurement."""
    error = df[name + "_err"]
    low, high = limits_of_agreement(df, name)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e7ec", lw=0.6)
    ax.scatter(
        (df[name] + df[name + "_mm"]) / 2,
        error,
        color="#b9522a",
        s=13,
        alpha=0.8,
        edgecolors="white",
        linewidths=0.35,
    )
    for label, y in [("Upper", high), ("Bias", error.mean()), ("Lower", low)]:
        color = "#0b696a" if label == "Bias" else "#455a73"
        ax.axhline(
            y,
            color=color,
            ls="-" if label == "Bias" else (0, (4, 3)),
            lw=1.1 if label == "Bias" else 0.85,
        )
        ax.text(
            1.025,
            y,
            f"{label}  {y:+.3f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=8,
            color=color,
            weight="bold" if label == "Bias" else "normal",
        )
    ax.margins(y=0.1)
    ax.set_xlabel(f"Mean of reference and predicted {name} (mm)")
    ax.set_ylabel(f"{name} difference (mm)")
    ax.spines[["right", "top"]].set_visible(False)


def overlays(df, axes):
    """Draw the reference and predicted ellipses in original image coordinates."""
    for axis, (_, row) in zip(axes, df.iterrows(), strict=True):
        axis.axis("off")
        image = cv2.imread(str(DATA / row.source / row.filename), 0)
        axis.imshow(image, cmap="gray", interpolation="none")
        axis.set_autoscale_on(False)
        for geom, color, style in [(GEOM, "#53f6ed", "-"), (PRED_GEOM, "#ffb12b", (0, (4, 2.2)))]:
            if row[geom].isna().any():
                continue
            xy = points(row[geom].to_numpy(float), "seg")
            axis.plot(*np.vstack([xy, xy[0]]).T, color=color, lw=1.05, ls=style)


def report_figures(df, summary, worst, dest):
    """Write agreement plots and the largest HC errors to a single PDF."""
    from matplotlib.backends.backend_pdf import PdfPages

    ink, muted, accent = "#142d46", "#496177", "#096967"

    def page(number, title, caption):
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        fig.text(
            0.065, 0.963, "HC18   /   HELD-OUT EVALUATION", weight="bold", color=accent, fontsize=9
        )
        fig.text(
            0.935,
            0.963,
            f"YOLO26s-seg    /    Epoch 200     •     {number:02d}",
            ha="right",
            color=muted,
        )
        fig.text(0.065, 0.919, title, fontsize=19, weight="bold")
        fig.text(0.065, 0.894, caption, fontsize=9, color=muted)
        return fig

    style = {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#a6b6c4",
        "axes.linewidth": 0.6,
        "xtick.color": muted,
        "ytick.color": muted,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
    with plt.rc_context(style), PdfPages(dest / "heldout_report.pdf") as pdf:
        fig = page(
            1,
            "Measurement agreement",
            f"{df.status.eq('ok').sum()} of {len(df)} scans measured across {df.exam.nunique()} examinations.   All values in millimetres.",
        )
        header = ["Measure", "MAE", "Bias", "P95 absolute", "Lower limit", "Upper limit"]
        for x, label in zip([0.065, 0.29, 0.41, 0.59, 0.76, 0.93], header):
            fig.text(
                x,
                0.855,
                label,
                weight="bold",
                ha="left" if label == "Measure" else "right",
                color=accent,
            )
        for i, name in enumerate(TARGETS):
            y = 0.832 - i * 0.021
            fig.text(0.065, y, name, weight="bold")
            row = summary.loc[name]
            for x, k in zip(
                [0.29, 0.41, 0.59, 0.76, 0.93], ["MAE", "bias", "P95", "lower95", "upper95"]
            ):
                fig.text(x, y, format(row[k], ".3f" if k in ("MAE", "P95") else "+.3f"), ha="right")
            agreement(df, name, ax=fig.add_axes([0.126, 0.585 - i * 0.234, 0.668, 0.166]))
        fig.text(
            0.065,
            0.041,
            "Difference = prediction − reference.   Dashed lines mark 95% limits of agreement (bias ± 1.96 sample SD).",
            color=muted,
            fontsize=8,
        )
        fig.text(
            0.065,
            0.025,
            "HC uses the supplied CSV reference. BPD and OFD are the short and long diameters of the annotation ellipse.",
            color=muted,
            fontsize=8,
        )
        pdf.savefig(fig, dpi=320)
        plt.close(fig)

        for offset in range(0, len(worst), 5):
            block = worst.iloc[offset : offset + 5]
            fig = page(
                2 + offset // 5,
                f"Largest HC errors    /    {offset + 1:02d}–{offset + len(block):02d}",
                "Ranked by absolute HC error.   Error = prediction − reference.   Measurements and errors in mm.",
            )
            band = fig.add_axes([0.065, 0.847, 0.87, 0.031])
            band.set_facecolor(ink)
            band.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
            for x, col, ls, txt in [
                (0.025, "#53f6ed", "-", "Reference ellipse"),
                (0.51, "#ffb12b", (0, (4, 2.2)), "Predicted ellipse"),
            ]:
                band.plot([x, x + 0.075], [0.5, 0.5], c=col, ls=ls, lw=1.6)
                band.text(x + 0.095, 0.5, txt, va="center", color="white", fontsize=9)
            axes = []
            for j, (_, r) in enumerate(block.iterrows()):
                top = 0.833 - j * 0.159
                axes.append(fig.add_axes([0.065, top - 0.145, 0.306, 0.145]))
                fig.text(
                    0.398,
                    top - 0.023,
                    f"{int(r['rank']):02d}    {r.filename}",
                    weight="bold",
                    fontsize=10.4,
                )
                fig.text(
                    0.935, top - 0.023, f"Confidence  {r.confidence:.4f}", ha="right", color=muted
                )
                for x, label in zip([0.643, 0.798, 0.935], ["Reference", "Predicted", "Error"]):
                    fig.text(x, top - 0.052, label, ha="right", color=accent, weight="bold")
                for k, name in enumerate(TARGETS):
                    y = top - 0.077 - 0.023 * k
                    fig.text(0.398, y, name, weight="bold")
                    for x, key in zip([0.643, 0.798, 0.935], [name, name + "_mm", name + "_err"]):
                        fig.text(
                            x,
                            y,
                            format(r[key], "+.3f" if key.endswith("_err") else ".3f"),
                            ha="right",
                            weight="bold" if key == "HC_err" else "normal",
                        )
            overlays(block, axes=axes)
            fig.text(
                0.065,
                0.025,
                "Confidence is the model’s detection score. Errors were calculated before rounding.",
                fontsize=8,
                color=muted,
            )
            pdf.savefig(fig, dpi=320)
            plt.close(fig)
