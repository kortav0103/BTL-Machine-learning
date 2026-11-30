# CelebA facial attribute classification

We compare frozen ResNet-18 and MobileNetV3-Large features on 40 CelebA
attributes. The experiment uses a majority baseline, logistic regression,
and a linear SVM. We select models by positive-class F1 on the official
validation split and report their scores on the test split.

## Open the notebook

From the repository root, run:

```bash
uv run --with jupyterlab jupyter lab notebooks/run_vision.ipynb
```

The notebook walks through data exploration, preprocessing, training, inference,
and evaluation. Its saved outputs are visible when you open it. To rerun the
analysis, point `existing_results` to an extracted results bundle. Set it to
`None` for a fresh experiment.

## Run from the terminal

```bash
uv sync
uv run python scripts/download_celeba.py --data-dir data
uv run python -m modules.vision.run --config configs/vision/celeba.json \
  --results-dir results_repro --export-bundle
```

The downloader uses the `flwrlabs/celeba` dataset checkpoint. Choose a new output
directory for each export. Start with `comparison.csv` for the scores or
`figures/` for the plots.

To predict on a new aligned face crop, pass the directory of a saved model:

```bash
uv run python -m modules.vision.predict \
  results_repro/Smiling/mobilenet_v3_large/logistic_regression face.jpg
```

The [report](report/main.pdf) discusses the three-attribute pilot and gives the
full 40-attribute comparison in Appendix D.
