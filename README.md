# Human Activity Recognition with Deep Learning

EE P 596 final project. Team: Chris Chen, Shihang Cao, Xiao Yang.

## Project Overview

Phones record motion all day. Recognizing what the user is doing supports fitness tracking, health monitoring and elderly care. We classify **6 activities** (walking, walking upstairs, walking downstairs, sitting, standing, laying) from **raw smartphone IMU windows**. Each window is 2.56 s at 50 Hz, i.e. 128 time steps × 9 channels (body acceleration, gyroscope and total acceleration, each on x/y/z).

The data is the public [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). A real product always meets new users, so we evaluate **subject-independently**: the 21 training subjects and the 9 test subjects are different people. Three training subjects (1, 11, 21) are held out for validation and early stopping.

We compare three networks on the raw signals against classical models on the dataset's 561 hand-crafted features:

| Model | Input | Params | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| SVM (RBF), baseline | 561 features | – | 0.9549 | 0.9540 |
| Logistic regression, baseline | 561 features | – | 0.9555 | 0.9554 |
| MLP | raw 128×9 | 724,742 | 0.9186 | 0.9187 |
| **1D residual CNN** | raw 128×9 | 490,054 | **0.9260** | **0.9266** |
| Bidirectional GRU | raw 128×9 | 104,838 | 0.9223 | 0.9231 |
| 1D residual CNN, *random split* | raw 128×9 | 490,054 | 0.9742 | 0.9760 |

These numbers come from `results/summary.md`, produced by `python src/main.py all`. Findings:

- All three networks pass our 90% target on unseen subjects. The CNN does best, since it learns local motion patterns along the time axis. The MLP, which flattens the window and ignores time order, does worst.
- The features hand-designed by domain experts still beat end-to-end learning on this small dataset (7k training windows).
- Most errors are **sitting vs. standing** (CNN F1 0.82 / 0.85). Both postures are static and differ only by a small tilt of the phone.
- Mixing subjects in a random split inflates CNN accuracy from 92.6% to 97.4%. A random split leaks each person's movement style into the test set, so it overstates how the model does on new users.

## Repository Structure

```
├── README.md
├── requirements.txt
├── src/
│   ├── main.py       # entry point: train / evaluate / baselines / random-split check
│   ├── utils.py      # data download + loading, normalization, metrics, plots, checkpoints
│   ├── model.py      # MLP, 1D residual CNN, bidirectional GRU
│   └── config.py     # all hyperparameters and paths (with explanations)
├── data/             # UCI HAR is downloaded here automatically (see data/README.md)
├── checkpoints/      # trained weights (cnn.pt, gru.pt, mlp.pt)
├── demo/
│   ├── demo.py       # demo script
│   ├── demo.ipynb    # same demo as a notebook
│   ├── samples.npz   # 30 raw test windows (5 per activity, unseen subjects)
│   └── make_samples.py
└── results/          # metrics JSON, confusion matrices, demo outputs
```

## Setup Instructions

Tested with Python 3.12 on Linux (WSL2) with an RTX 3060 Laptop GPU. A GPU is optional: the demo runs on CPU in a few seconds, and full training on CPU takes roughly 10–15 minutes.

1. Clone the repository:
   ```bash
   git clone https://github.com/CChen19/har-dl.git
   cd har-dl
   ```
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   This installs PyTorch's default build. For a specific CUDA version, first install PyTorch following <https://pytorch.org/get-started/locally/>.
4. (Only needed for training; the demo does not need it.) The dataset (~60 MB) downloads automatically into `data/` the first time `src/main.py` runs. The UCI server is sometimes slow (we measured ~30 KB/s, i.e. up to ~30 min). For a manual download, see [data/README.md](data/README.md).

## How to Run

All commands run from the repository root.

### Demo

```bash
python demo/demo.py
```

Alternatively, open `demo/demo.ipynb` in Jupyter and run all cells.

The demo:
1. loads the pre-trained 1D-CNN from `checkpoints/cnn.pt`, downloading it from the release link below if missing;
2. classifies the 30 sample windows in `demo/samples.npz`, taken from test subjects never seen in training;
3. writes `results/demo_predictions.csv` and `results/demo_predictions.png`.

To run the demo with another model, pass a checkpoint: `python demo/demo.py --checkpoint checkpoints/gru.pt`.

### Comparing the released checkpoints on CPU

Run `python src/compare.py` for the 30 bundled demo windows. Run
`python src/compare.py --split test` for the official held-out subjects
(the dataset downloads on first use). Both commands load the existing weights.

Under `results/comparison/demo/` or `results/comparison/test/`, `summary.md`
compares accuracy, the most frequent directed confusion and paired outcomes.
Each pair is evaluated on identical windows. `subjects.csv` gives window counts
and accuracy by subject. `errors.csv` lists each window missed by at least one
model, with the true label, all three predictions and their softmax confidences.
Use the full test split for performance claims. The demo contains five selected
windows per activity.

### Training and evaluation

```bash
python src/main.py all                       # baselines + MLP/CNN/GRU + random-split check (~2 min on GPU)
python src/main.py train --model cnn         # one network: mlp | cnn | gru
python src/main.py baseline                  # SVM + logistic regression on the 561 features
python src/main.py random-split --model cnn  # same network on a random, subject-mixed split
python src/main.py evaluate --checkpoint checkpoints/cnn.pt
```

Each training run saves `checkpoints/<model>.pt` and writes `results/metrics_<model>.json` (accuracy, macro-F1, per-class F1, confusion matrix, training curve) and `results/confusion_<model>.png`.

## Expected Output

`python demo/demo.py` prints one line per window and a summary:

```
Loaded cnn (subject-wise test acc 0.9260) on cuda

 #  subject  true        predicted   conf
 0       13  WALKING     WALKING     0.97
 1       12  WALKING     WALKING     0.92
 ...
15       18  SITTING     STANDING    0.50  <- wrong
 ...
19        2  SITTING     STANDING    0.90  <- wrong
 ...
29        9  LAYING      LAYING      0.96

28/30 correct on unseen test subjects
Wrote results/demo_predictions.csv
Wrote results/demo_predictions.png
```

`results/demo_predictions.png` shows one window per activity with the model's prediction. The walking activities are periodic. The static postures are flat and differ only in the gravity offset, which is why the two mistakes are sitting → standing.

![demo output](results/demo_predictions.png)

## Pre-trained Model

| Model | File | Link |
|---|---|---|
| 1D residual CNN (used by the demo) | `cnn.pt` (2 MB) | <https://github.com/CChen19/har-dl/releases/download/v1.0/cnn.pt> |
| Bidirectional GRU | `gru.pt` | <https://github.com/CChen19/har-dl/releases/download/v1.0/gru.pt> |
| MLP | `mlp.pt` | <https://github.com/CChen19/har-dl/releases/download/v1.0/mlp.pt> |

The same files are also committed in `checkpoints/`. Each checkpoint is a dict holding the `state_dict`, the model name and constructor arguments, and the per-channel normalization mean/std from the training set. It loads with `utils.load_checkpoint(path)` (see [PyTorch: saving and loading models](https://pytorch.org/tutorials/beginner/saving_loading_models.html)).

## Reproducibility: Hyperparameters and Training Setup

All values are in [`src/config.py`](src/config.py), each with a comment explaining it.

| Setting | Value | Reason |
|---|---|---|
| Split | official subject-wise split: 21 train / 9 test subjects; subjects 1, 11, 21 held out for validation | measures generalization to new people |
| Input normalization | per-channel mean/std from the training windows only | no test statistics leak into training |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 | stable defaults for all three models |
| LR schedule | cosine annealing over 60 epochs | smooth decay without extra tuning |
| Batch size | 64 | ~110 steps/epoch, fast on GPU or CPU |
| Loss | cross-entropy, label smoothing 0.05 | sitting/standing labels are partly ambiguous |
| Early stopping | keep the best val macro-F1 checkpoint; stop after 10 epochs without improvement | avoids overfitting the small training set |
| MLP | 1152 → 512 → 256 → 6, BatchNorm + ReLU + dropout 0.3 | baseline that ignores time order |
| 1D-CNN | stem conv (64) + 3 residual blocks (64, 128, 128), kernel 7, stride 2 in blocks 2–3, global average pooling, dropout 0.3 | local motion patterns; kernel 7 ≈ 0.14 s |
| GRU | 2-layer bidirectional GRU, hidden 64, dropout 0.3; head on [mean over time, last step] | models the whole sequence |
| SVM / LR baselines | RBF SVM C=10; logistic regression C=1; standardized 561 features | reproduces the classical approach of the dataset paper |
| Seed | 0, with deterministic cuDNN | repeated runs on the same machine give identical numbers |

Training stopped at the best validation epoch: MLP epoch 21, CNN epoch 10, GRU epoch 15. The full `python src/main.py all` takes about 1.5 minutes on an RTX 3060 Laptop GPU. A different GPU, CPU or library version can shift results by a few tenths of a percent.

## Acknowledgments

- **Dataset**: D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* ESANN 2013. [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), CC BY 4.0.
- The residual block follows K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016, adapted to 1D convolutions.
- Built with [PyTorch](https://pytorch.org/), [scikit-learn](https://scikit-learn.org/), NumPy, pandas and Matplotlib.
- Course: EE P 596, University of Washington.
