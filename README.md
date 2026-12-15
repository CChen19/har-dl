# Human Activity Recognition with Deep Learning

EE P 596 final project. Team: Chris Chen, Shihang Cao, Xiao Yang.

## Project Overview

Phones record motion all day. Recognizing what the user is doing supports fitness tracking, health monitoring and elderly care. We classify **6 activities** (walking, walking upstairs, walking downstairs, sitting, standing, laying) from **raw smartphone IMU windows**. Each window is 2.56 s at 50 Hz, i.e. 128 time steps × 9 channels (body acceleration, gyroscope and total acceleration, each on x/y/z).

The data is the public [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). A real product always meets new users, so we evaluate **subject-independently**: the 21 training subjects and the 9 test subjects are different people. Three training subjects (1, 11, 21) are held out for validation and early stopping.

We compare three networks on the raw signals against classical models on the dataset's 561 hand-crafted features:

| Model | Input | Params | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| SVM (RBF), baseline | 561 features | – | 0.9515 | 0.9504 |
| Logistic regression, baseline | 561 features | – | 0.9454 | 0.9455 |
| MLP | raw 128×9 | 724,742 | 0.9145 | 0.9155 |
| **1D residual CNN** | raw 128×9 | 490,054 | **0.9284** | **0.9296** |
| Bidirectional GRU | raw 128×9 | 104,838 | 0.9206 | 0.9212 |
| 1D residual CNN, *random split* | raw 128×9 | 490,054 | 0.9688 | 0.9709 |

These numbers come from `results/summary.md`, produced by `python src/main.py all`. Findings:

- All three networks pass our 90% target on unseen subjects. The CNN does best, since it learns local motion patterns along the time axis. The MLP, which flattens the window and ignores time order, does worst. These are single-seed runs, so the 0.8-point gap between the CNN and the GRU may be within run-to-run noise.
- The features hand-designed by domain experts still beat end-to-end learning on this small dataset (7k training windows): SVM 95.2% vs. CNN 92.8%.
- Most errors are **sitting vs. standing**: 175 of the CNN's 211 test errors (F1 0.82 / 0.83). Both postures are static and differ only by a small tilt of the phone.
- That one confusion accounts for the whole gap to the hand-crafted features. On sitting/standing the CNN makes 175 errors vs. the SVM's 71; on all other activities it makes fewer (36 vs. 72). The 561 features include explicit gravity-angle features, which capture the tilt.
- Mixing subjects in a random split inflates CNN accuracy from 92.8% to 96.9%, and every remaining error is then sitting vs. standing. A random split leaks each person's movement style into the test set, so it overstates how the model does on new users.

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

Tested with Python 3.12 on Linux (WSL2) with an RTX 3060 Laptop GPU. A GPU is optional: the demo runs on CPU in a few seconds, and full training on CPU takes about 17 minutes on 2 cores.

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
Loaded cnn (subject-wise test acc 0.9284) on cpu

 #  subject  true        predicted   conf
 0       13  WALKING     WALKING     0.99
 1       12  WALKING     WALKING     0.94
 ...
15       18  SITTING     SITTING     0.50
 ...
19        2  SITTING     STANDING    0.85  <- wrong
 ...
29        9  LAYING      LAYING      0.97

29/30 correct on unseen test subjects
Wrote results/demo_predictions.csv
Wrote results/demo_predictions.png
```

`results/demo_predictions.png` shows one window per activity with the model's prediction. The walking activities are periodic. The static postures are flat and differ only in the gravity offset, which is why the one mistake is sitting → standing, and why several correct sitting windows have low confidence (0.50–0.64).

![demo output](results/demo_predictions.png)

## Pre-trained Model

| Model | File | Link |
|---|---|---|
| 1D residual CNN (used by the demo) | `cnn.pt` (2 MB) | <https://github.com/CChen19/har-dl/releases/download/v1.1/cnn.pt> |
| Bidirectional GRU | `gru.pt` | <https://github.com/CChen19/har-dl/releases/download/v1.1/gru.pt> |
| MLP | `mlp.pt` | <https://github.com/CChen19/har-dl/releases/download/v1.1/mlp.pt> |

The same files are also committed in `checkpoints/`. Each checkpoint is a dict holding the `state_dict`, the model name and constructor arguments, and the per-channel normalization mean/std from the training set. Everything is stored as tensors or plain Python types, so `utils.load_checkpoint(path)` loads it with `torch.load(..., weights_only=True)`, which cannot run code hidden in a downloaded file (see [PyTorch: saving and loading models](https://pytorch.org/tutorials/beginner/saving_loading_models.html)). Checkpoints from release v1.0 stored NumPy arrays; convert a trusted one with `python tools/convert_checkpoint.py checkpoints/cnn.pt`.

## Reproducibility: Hyperparameters and Training Setup

All values are in [`src/config.py`](src/config.py), each with a comment explaining it.

| Setting | Value | Reason |
|---|---|---|
| Split | official subject-wise split: 21 train / 9 test subjects; subjects 1, 11, 21 held out for validation | measures generalization to new people |
| Input normalization | per-channel mean/std from the training windows only | no test statistics leak into training |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 | stable defaults for all three models |
| LR schedule | halve the LR after 3 epochs without val macro-F1 improvement (`ReduceLROnPlateau`) | early stopping ends runs after 10–25 epochs, so the LR must drop within that window |
| Batch size | 64 | ~110 steps/epoch, fast on GPU or CPU |
| Loss | cross-entropy, label smoothing 0.05 | sitting/standing labels are partly ambiguous |
| Early stopping | keep the best val macro-F1 checkpoint; stop after 10 epochs without improvement | avoids overfitting the small training set |
| MLP | 1152 → 512 → 256 → 6, BatchNorm + ReLU + dropout 0.3 | baseline that ignores time order |
| 1D-CNN | stem conv (64) + 3 residual blocks (64, 128, 128), kernel 7, stride 2 in blocks 2–3, global average pooling, dropout 0.3 | local motion patterns; kernel 7 ≈ 0.14 s |
| GRU | 2-layer bidirectional GRU, hidden 64, dropout 0.3; head on [mean over time, final hidden state of each direction] | models the whole sequence |
| SVM / LR baselines | RBF SVM and logistic regression on standardized 561 features; C picked from a small grid by val macro-F1; trained on the same 18 subjects as the networks | reproduces the classical approach of the dataset paper, with the same data and model selection as the networks |
| Seed | 0, with deterministic cuDNN and `torch.use_deterministic_algorithms` (warn-only) | repeated runs on the same machine should give the same numbers; ops without a deterministic version print a warning |

Best validation epochs: MLP 10, CNN 10, GRU 18 (random-split CNN: 51). The baselines picked C = 10 (SVM) and C = 0.1 (logistic regression). The results above were produced on CPU (2 cores, about 17 minutes for `python src/main.py all`). A different GPU, CPU or library version can shift results by a few tenths of a percent.

## Acknowledgments

- **Dataset**: D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* ESANN 2013. [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), CC BY 4.0.
- The residual block follows K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016, adapted to 1D convolutions.
- Built with [PyTorch](https://pytorch.org/), [scikit-learn](https://scikit-learn.org/), NumPy, pandas and Matplotlib.
- Course: EE P 596, University of Washington.
