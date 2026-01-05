# src/evaluate.py
import torch
import argparse
from src.data import get_datasets_and_loaders
from src.model import build_model
from src.utils import load_checkpoint, compute_metrics, make_logger
import numpy as np

def test(model, loader, device):
    model.eval()
    preds=[]
    targets=[]
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device)
            out = model(x)
            preds.extend(out.argmax(1).cpu().numpy())
            targets.extend(y.numpy())
    metrics = compute_metrics(targets, preds)
    return metrics

def main(args):
    logger = make_logger("eval")
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_cuda else "cpu")
    train_loader, val_loader, test_loader, classes = get_datasets_and_loaders(
        data_dir=args.data_dir, batch_size=args.batch_size, val_split=args.val_split, num_workers=4, seed=args.seed
    )
    model = build_model(num_classes=len(classes), pretrained=False, device=device)
    ckpt = load_checkpoint(args.checkpoint_path, device=device)
    model.load_state_dict(ckpt['model_state_dict'])
    logger.info("Loaded checkpoint.")
    metrics = test(model, test_loader, device)
    logger.info(f"Test accuracy: {metrics['accuracy']:.4f}")
    logger.info("Classification report:\n" + metrics['report'])
    # If you want the confusion matrix:
    logger.info("Confusion matrix:\n" + str(metrics['confusion_matrix']))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-cuda", action="store_true")
    args = parser.parse_args()
    main(args)
