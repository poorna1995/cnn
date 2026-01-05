# src/utils.py
import os
import random
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import logging

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_logger(name="train", level=logging.INFO):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger

def save_checkpoint(state, checkpoint_dir, filename="checkpoint.pth"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, filename)
    torch.save(state, path)

def load_checkpoint(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device)
    return checkpoint

def compute_metrics(y_true, y_pred, target_names=None):
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    cm = confusion_matrix(y_true, y_pred)
    return {"accuracy": acc, "report": report, "confusion_matrix": cm}
