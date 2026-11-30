"""Render the report's Grad-CAM grid from saved pilot probes and test crops."""

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from modules.vision.data.preprocessing import build_transform
from modules.vision.features.extraction import build_extractor
from modules.vision.features.gradcam import predicted_class_map

TARGETS = ("Eyeglasses", "Male", "Smiling")
EXTRACTOR = "mobilenet_v3_large"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("report/figures/gradcam"))
    args = parser.parse_args()

    torch.set_num_threads(2)
    encoder, _ = build_extractor(EXTRACTOR)
    encoder.requires_grad_(False)
    transform = build_transform({"resize": 224})
    comparison = pd.read_csv(args.results / "comparison.csv")
    figure = plt.figure(figsize=(7.2, 7.1))
    grid = figure.add_gridspec(3, 2, left=0.02, right=0.98, bottom=0.04, top=0.94,
                              wspace=0.17, hspace=0.40)
    for row, target in enumerate(TARGETS):
        runs = comparison.query("target == @target and extractor == @EXTRACTOR")
        best = runs.loc[runs.val_f1.idxmax()]
        run = args.results / target / EXTRACTOR / best.classifier
        model = joblib.load(run / "model.joblib")
        predictions = pd.read_csv(run / "predictions.csv").sort_values("image_id")
        crops = args.results / "comparison_crops" / target
        available = {path.name for path in crops.glob("*.png")}
        for col, expected in enumerate((1, 0)):
            cases = predictions.query("y_true == @expected and y_pred == @expected")
            cell = grid[row, col].subgridspec(1, 2, wspace=0.06)
            for case in cases.itertuples(index=False):
                if case.image_id not in available:
                    continue
                with Image.open(crops / case.image_id) as source:
                    photo = source.convert("RGB")
                label, heatmap = predicted_class_map(
                    encoder, encoder.features[-1], model, transform(photo).unsqueeze(0)
                )
                if label == expected and np.isfinite(heatmap).all() and heatmap.max() > 0:
                    break
            else:
                raise ValueError(f"No verified test crop for {target}={expected}")

            original, overlay = [figure.add_subplot(cell[0, index]) for index in range(2)]
            for axis in (original, overlay):
                axis.imshow(photo)
                axis.set_axis_off()
            width, height = photo.size
            overlay.imshow(heatmap, cmap="inferno", alpha=0.68 * heatmap, vmin=0, vmax=1,
                           extent=(-0.5, width - 0.5, height - 0.5, -0.5))
            original.set_title(f"{target} = {label}", fontsize=9)
            overlay.set_title("Grad-CAM", fontsize=9)
            original.text(0.5, -0.06, case.image_id, transform=original.transAxes,
                          ha="center", va="top", fontsize=7)
            print(f"{target} {case.image_id}: prediction={label}, recorded={case.y_pred}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output.with_suffix(".pdf"), dpi=300)
    figure.savefig(args.output.with_suffix(".png"), dpi=300)


if __name__ == "__main__":
    main()
