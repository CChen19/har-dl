"""Hyperparameters and training setup.

Every number used by training and evaluation lives here so a run can be
reproduced by reading one file. Reasons for each choice are in the comments.
"""
from pathlib import Path

# ----------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"           # dataset is downloaded here
DATASET_DIR = DATA_DIR / "UCI HAR Dataset"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
DEMO_DIR = ROOT / "demo"

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)

# ------------------------------------------------------------------ data
# The 9 raw inertial channels, in the order they are stacked (last axis).
CHANNELS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
CLASSES = ["WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
SEQ_LEN = 128            # 2.56 s at 50 Hz
N_CHANNELS = len(CHANNELS)
N_CLASSES = len(CLASSES)

# The official split is already subject-wise (21 train / 9 test subjects).
# Three of the 21 training subjects are held out for validation / early
# stopping, so no test subject is ever seen before the final evaluation.
VAL_SUBJECTS = [1, 11, 21]

# ------------------------------------------------------------- training
SEED = 0
BATCH_SIZE = 64          # ~110 steps per epoch on 7k windows; fits any GPU/CPU
MAX_EPOCHS = 60          # upper bound; early stopping normally ends sooner
PATIENCE = 10            # epochs without val macro-F1 improvement before stop
LR = 1e-3                # Adam default; stable for all three models
WEIGHT_DECAY = 1e-4      # light L2 (AdamW) against overfitting 7k windows
LABEL_SMOOTHING = 0.05   # sitting/standing labels are partly ambiguous
# LR schedule: halve the LR when val macro-F1 stalls. Early stopping ends runs
# after 10-25 epochs, so a cosine schedule over MAX_EPOCHS barely decayed.
LR_FACTOR = 0.5          # multiply LR by this on a plateau
LR_PATIENCE = 3          # epochs without val improvement before lowering LR
                         # (must be < PATIENCE so the LR drops before stopping)

# Per-model settings. Sizes are kept small (0.1M-0.75M parameters) because the
# dataset is small and training must finish in minutes on a laptop GPU.
MODELS = {
    # Flattened 128x9 window -> 2 hidden layers. Sees no temporal structure,
    # so it is the deep-learning baseline.
    "mlp": dict(hidden=[512, 256], dropout=0.3),
    # 1D-CNN: stem conv + 3 residual blocks, stride 2 in blocks 2-3, then
    # global average pooling. Kernel 7 at 50 Hz covers 0.14 s of motion.
    "cnn": dict(channels=[64, 128, 128], kernel=7, dropout=0.3),
    # 2-layer bidirectional GRU over the 128 time steps; head on [mean over
    # time, final hidden state of each direction].
    "gru": dict(hidden=64, layers=2, dropout=0.3, bidirectional=True),
}

# Classical baselines on the 561 hand-crafted features (Anguita et al. 2013).
# C is picked by validation accuracy on VAL_SUBJECTS, and the final model is
# trained on the same 18 subjects as the networks, so both sides see the same
# data and use the validation subjects only for model selection.
SVM_C_GRID = [0.1, 1.0, 10.0, 100.0]    # RBF SVM
LR_C_GRID = [0.01, 0.1, 1.0, 10.0]      # multinomial logistic regression

# ------------------------------------------------------------ pretrained
# Released weights of the best network (1D-CNN). demo/demo.py downloads this
# file into checkpoints/ if it is not there yet.
# v1.1 uses the safe checkpoint format (see utils.save_checkpoint); v1.0 files
# can be converted with tools/convert_checkpoint.py.
PRETRAINED_URL = "https://github.com/CChen19/har-dl/releases/download/v1.1/cnn.pt"
DEMO_SAMPLES = DEMO_DIR / "samples.npz"
