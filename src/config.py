import torch
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_DIR = os.path.join(BASE_DIR, 'data', 'images')
MASK_DIR = os.path.join(BASE_DIR, 'data', 'masks')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

LEARNING_RATE = 1e-4
BATCH_SIZE = 16
NUM_EPOCHS = 20
IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)
