# src/train.py
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import argparse
from src.data import get_datasets_and_loaders
from src.model import build_model
from src.utils import set_seed, make_logger, save_checkpoint, compute_metrics
import os

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = []
    preds = []
    targets = []
    for x,y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        preds.extend(out.argmax(1).cpu().numpy())
        targets.extend(y.cpu().numpy())
    metrics = compute_metrics(targets, preds)
    return sum(losses)/len(losses), metrics

def validate(model, loader, criterion, device):
    model.eval()
    losses = []
    preds=[]
    targets=[]
    with torch.no_grad():
        for x,y in tqdm(loader, desc="val", leave=False):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            losses.append(loss.item())
            preds.extend(out.argmax(1).cpu().numpy())
            targets.extend(y.cpu().numpy())
    metrics = compute_metrics(targets, preds)
    return sum(losses)/len(losses), metrics

def main(args):
    set_seed(args.seed)
    logger = make_logger("train")
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_cuda else "cpu")
    logger.info(f"Using device: {device}")

    train_loader, val_loader, test_loader, classes = get_datasets_and_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_split=args.val_split,
        num_workers=args.num_workers,
        seed=args.seed
    )

    model = build_model(num_classes=len(classes), pretrained=args.pretrained, device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

    best_val_acc = 0.0
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    for epoch in range(1, args.epochs+1):
        logger.info(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()

        logger.info(f"Train loss: {train_loss:.4f}, Train acc: {train_metrics['accuracy']:.4f}")
        logger.info(f"Val   loss: {val_loss:.4f}, Val   acc: {val_metrics['accuracy']:.4f}")

        # save best
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'classes': classes
            }, args.checkpoint_dir, filename="best.pth")
            logger.info(f"Saved new best model (val_acc={best_val_acc:.4f})")

    # After training, save final
    save_checkpoint({'model_state_dict': model.state_dict(), 'classes': classes}, args.checkpoint_dir, filename="final.pth")
    logger.info("Training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--use-cuda", action="store_true")
    args = parser.parse_args()
    main(args)
