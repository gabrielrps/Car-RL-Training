"""
config.py — All hyperparameters and paths in one place.
Edit this file to tune the agent without touching any other module.
"""
import torch

# ─── Environment ──────────────────────────────────────────────────────────────
ENV_NAME = "CarRacing-v3"
# CarRacing discrete actions: 0=nothing, 1=left, 2=right, 3=gas, 4=brake

# ─── Preprocessing ────────────────────────────────────────────────────────────
FRAME_SIZE  = 84   # resize frames to FRAME_SIZE × FRAME_SIZE
FRAME_STACK = 4    # stack this many consecutive grayscale frames
FRAME_SKIP  = 8    # repeat action for this many raw frames (action repeat)

# ─── Neural network ───────────────────────────────────────────────────────────
USE_DUELING    = True   # Dueling DQN streams
USE_DOUBLE_DQN = True   # Double DQN target computation

# ─── Training ─────────────────────────────────────────────────────────────────
LEARNING_RATE         = 0.00025
GAMMA                 = 0.99         # longer horizon suits CarRacing
BATCH_SIZE            = 64
REPLAY_BUFFER_SIZE    = 100_000      # maximum transitions stored
MIN_REPLAY_SIZE       = 5_000        # warm-up steps before training starts
MAX_EPISODES          = 10_000
MAX_STEPS_PER_EPISODE = 500          # CarRacing episodes are ~1000 steps
TRAIN_FREQ            = 4            # train every N environment steps
TARGET_UPDATE_FREQ    = 5_000        # hard-copy online → target every N steps
GRADIENT_CLIP         = 10.0         # max-norm gradient clipping

# ─── Epsilon-greedy exploration ───────────────────────────────────────────────
EPSILON_START       = 1.0
EPSILON_END         = 0.05
EPSILON_DECAY_STEPS = 200_000   # linear decay over this many env steps

# ─── Checkpointing ────────────────────────────────────────────────────────────
CHECKPOINT_DIR     = "checkpoints"
CHECKPOINT_FREQ    = 100         # save a versioned checkpoint every N episodes
KEEP_LAST_N        = 5           # retain only the N most recent versioned saves
BEST_MODEL_PATH    = "checkpoints/best_model.pth"
SAVE_REPLAY_BUFFER = False       # replay buffer can reach ~5 GB; disable by default

# ─── Logging & video ─────────────────────────────────────────────────────────
LOG_DIR   = "runs/carracing_rl"
VIDEO_DIR = "videos"

# ─── GPU optimizations ───────────────────────────────────────────────────────
USE_AMP          = True   # Automatic Mixed Precision (float16) — ~2x faster on 4070
USE_TORCH_COMPILE = False  # torch.compile requer Triton, indisponível no Windows

# ─── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
