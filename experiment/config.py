"""
Central configuration for the proposed 3-component fusion pipeline.
All hyper-parameters live here — no magic numbers scattered in code.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

# ── Dataset paths ─────────────────────────────────────────────────────────────
DATASETS = {
    "CT-MRI": {
        "train": {
            "A": os.path.join(ROOT, "datasets/anhvv/data_CT-MRI/train/CT"),
            "B": os.path.join(ROOT, "datasets/anhvv/data_CT-MRI/train/MRI"),
        },
        "test": {
            "A": os.path.join(ROOT, "datasets/anhvv/data_CT-MRI/test/CT"),
            "B": os.path.join(ROOT, "datasets/anhvv/data_CT-MRI/test/MRI"),
        },
    },
    "PET-MRI": {
        "train": {
            "A": os.path.join(ROOT, "datasets/anhvv/data_PET-MRI/train/PET"),
            "B": os.path.join(ROOT, "datasets/anhvv/data_PET-MRI/train/MRI"),
        },
        "test": {
            "A": os.path.join(ROOT, "datasets/anhvv/data_PET-MRI/test/PET"),
            "B": os.path.join(ROOT, "datasets/anhvv/data_PET-MRI/test/MRI"),
        },
    },
    "SPECT-MRI": {
        "train": {
            "A": os.path.join(ROOT, "datasets/anhvv/data_SPECT-MRI/train/SPECT"),
            "B": os.path.join(ROOT, "datasets/anhvv/data_SPECT-MRI/train/MRI"),
        },
        "test": {
            "A": os.path.join(ROOT, "datasets/anhvv/data_SPECT-MRI/test/SPECT"),
            "B": os.path.join(ROOT, "datasets/anhvv/data_SPECT-MRI/test/MRI"),
        },
    },
}

# ── MLGF decomposition ────────────────────────────────────────────────────────
MLGF = dict(
    r_large=45,     # radius for BG (very smooth base)
    r_medium=15,    # radius for BG+LS (medium smooth)
    eps=0.2,        # guided filter regularisation — large enough that BG is a
                    # TRUE smooth base (eps=0.01 left BG≈image → degenerate
                    # decomposition; structure now lives in LS+SS as intended)
)

# ── Base fusion: Meta-heuristic ───────────────────────────────────────────────
MH = dict(
    block_size=16,          # block-wise search: 256//16 = 16×16 blocks → 256 vars
    population=20,          # swarm size
    max_iter=80,            # max iterations per image
    # Fitness weights: f = α·EN + β·SSIM + γ·MI + δ·Qabf
    w_en=0.25,
    w_ssim=0.35,
    w_mi=0.25,
    w_qabf=0.15,
    smooth_sigma=8.0,       # Gaussian to smooth block map → avoid block artifact
)

# ── Detail fusion: Hybrid CNN-Mamba network ───────────────────────────────────
NET = dict(
    in_ch=2,            # concat(SS_A, SS_B)
    base_ch=32,         # feature channels in each block
    mamba_d_state=16,   # Mamba SSM state dimension
    mamba_d_conv=4,     # Mamba conv width
    mamba_expand=2,     # Mamba expansion factor
    freq_ratio=0.5,     # portion of channels for FFT branch in FEB
)

# ── Training ──────────────────────────────────────────────────────────────────
TRAIN = dict(
    epochs=100,
    batch_size=8,
    lr=1e-4,
    weight_decay=1e-4,
    patch_size=128,         # random crop for training
    num_workers=4,
    save_every=10,          # checkpoint every N epochs
    datasets=["CT-MRI", "PET-MRI", "SPECT-MRI"],
    # Loss weights: L = w_grad·Lgrad + w_ssim·LMS-SSIM + w_l1·LL1 + w_freq·Lfreq + w_edge·Ledge
    w_grad=10.0,
    w_ssim=1.0,
    w_l1=1.0,
    w_freq=0.5,
    w_edge=0.1,
)

# ── Output paths ──────────────────────────────────────────────────────────────
CKPT_DIR    = os.path.join(ROOT, "experiment/checkpoints")
RESULT_DIR  = os.path.join(ROOT, "experiment/results")
LOG_DIR     = os.path.join(ROOT, "experiment/logs")

os.makedirs(CKPT_DIR,   exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(LOG_DIR,    exist_ok=True)
