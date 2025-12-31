import torch

BATCH_SIZE = 60
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
NUM_CLASSES = 10
MODEL_PATH = "models/MulticlassCNN.pth"
DATASET_PATH = "dataset/"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
