# HC18: fetal head circumference from ultrasound

Automatic measurement of fetal head circumference (HC) from 2D ultrasound: segment the skull, fit an ellipse, report the circumference in millimetres.

<p align="center">
  <img src="paper_figures/segmentation_examples/segmentation_250_HC.png" alt="Ultrasound image, ground truth and predicted skull segmentation" width="85%">
</p>

## Result

Solo entry on the [HC18 Grand Challenge](https://hc18.grand-challenge.org/) hidden test set, submitted June 2026:

| Leaderboard rank | Mean absolute difference | Dice |
|---|---|---|
| **4th of 2,232 submissions** | **1.69 ± 1.60 mm** | **98.1%** |

That entry used a 25-model segmentation ensemble (EfficientNet-B4/B5 encoders with UNet++, DeepLabV3+, FPN and MANet decoders), mean-mask averaging and OpenCV ellipse fitting. Model selection relied on a group-aware out-of-fold validation harness that tracked the hidden-test score closely, so I could compare ideas without spending submissions.

One finding worth sharing: a large part of the remaining error does not come from segmentation at all. Converting a near-perfect mask into an ellipse introduces roughly 0.85 mm of error on its own, which helps explain why many strong entries plateau at a similar score.

## What is in this repository

This repo holds the earlier single-model pipeline that the ensemble grew out of:

- **Model:** memory-efficient attention U-Net (8.3M parameters) with instance norm, mixed precision and gradient checkpointing, trainable on a 4 GB GPU
- **Training:** three phases at increasing resolution (256×192, 320×240, 384×288), with ultrasound-specific augmentation (acoustic shadows, speckle noise)
- **Ellipse fitting:** RANSAC with multi-scale fitting, IoU refinement and range checks, plus a fallback cascade so a bad mask never produces an impossible circumference

On a held-out validation split this single model reached **97.82% Dice** and **0.85 mm** mean absolute difference.

| Phase | Resolution | Validation Dice |
|---|---|---|
| 1 | 256×192 | 97.45% |
| 2 | 320×240 | 97.74% |
| 3 | 384×288 | 97.82% |

<p align="center">
  <img src="ellipse_visualizations/ellipse_fitting_038_HC.png" alt="Ellipse fitting comparison on one ultrasound image" width="85%">
</p>

## Run it

```bash
git clone https://github.com/Shubham2582/HC18.git
cd HC18
pip install -r requirements.txt

# prepare the HC18 data (download it from the challenge site first)
PYTHONPATH=. python scripts/prepare_data.py

# train the three phases in order
PYTHONPATH=. python scripts/train.py --phase 1
PYTHONPATH=. python scripts/train.py --phase 2 --resume checkpoints/best_model_phase1.pth
PYTHONPATH=. python scripts/train.py --phase 3 --resume checkpoints/best_model_phase2.pth

# evaluate with robust ellipse fitting
PYTHONPATH=. python scripts/predict.py --checkpoint checkpoints/best_model_phase3.pth \
    --phase 3 --evaluation_mode --fitting_method robust
```

Paths and hyperparameters live in `configs/config.py`.

## Layout

```
configs/        paths and hyperparameters
scripts/        data prep, training, prediction, analysis
src/model/      attention U-Net
src/training/   losses and trainer
src/postprocessing/  ellipse fitting
paper_figures/, ellipse_visualizations/  result figures
```

## Data and license

The HC18 dataset is provided by the challenge organisers (van den Heuvel et al., 2018) under its own terms and is not included here. Code is MIT licensed.
