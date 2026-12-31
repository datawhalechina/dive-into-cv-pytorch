IMAGE_SIZE = 256
TRAIN_SAMPLES = 240
TEST_SAMPLES = 60

TRAIN_SEED = 42
TEST_SEED = 2025

BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 1e-3

NUM_WORKERS = 0          # CPU教学实验使用0，兼容性更好
DEVICE = "cpu"           # 本实验默认使用CPU

OUTPUT_DIR = "outputs"
MODEL_PATH = f"{OUTPUT_DIR}/mini_unet.pth"
DATASET_FIGURE_PATH = f"{OUTPUT_DIR}/sample_dataset.png"
LOSS_FIGURE_PATH = f"{OUTPUT_DIR}/training_loss.png"
PREDICTION_FIGURE_PATH = f"{OUTPUT_DIR}/predictions.png"
