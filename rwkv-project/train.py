"""
Training script for RWKV Language Model
-----------------------------------------
Usage:
    python train.py --data data/input.txt --epochs 20
"""

import os
import argparse
import torch
from torch.utils.data import DataLoader

from rwkv_model import RWKVLanguageModel, RWKVConfig
from dataset import CharTokenizer, TextDataset, load_text, train_val_split


def train(args):
    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    text = load_text(args.data)
    train_text, val_text = train_val_split(text, val_ratio=0.1)

    tokenizer = CharTokenizer(train_text)
    tokenizer.save("tokenizer.json")
    print(f"Vocab size : {tokenizer.vocab_size}")
    print(f"Train chars: {len(train_text):,}  |  Val chars: {len(val_text):,}")

    train_ds = TextDataset(train_text, tokenizer, ctx_len=args.ctx_len)
    val_ds   = TextDataset(val_text,   tokenizer, ctx_len=args.ctx_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, drop_last=True)

    # ── Model ─────────────────────────────────────────────────────────────
    config = RWKVConfig(
        vocab_size=tokenizer.vocab_size,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        ctx_len=args.ctx_len,
        dropout=args.dropout,
    )
    model = RWKVLanguageModel(config).to(device)
    print(f"Parameters : {model.count_params():,}")

    # ── Optimizer ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    os.makedirs("checkpoints", exist_ok=True)

    # ── Training loop ─────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            if (step + 1) % args.log_every == 0:
                avg = total_loss / (step + 1)
                print(f"  Epoch {epoch}/{args.epochs} | Step {step+1}/{len(train_loader)} | Loss {avg:.4f}")

        scheduler.step()

        # Validation
        val_loss = evaluate(model, val_loader, device)
        train_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch:3d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = "checkpoints/best_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "config": config.__dict__,
                "val_loss": val_loss,
            }, ckpt_path)
            print(f"  ✓ Best model saved → {ckpt_path}")

    print(f"\nTraining done. Best val loss: {best_val_loss:.4f}")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
    return total_loss / len(loader)


def parse_args():
    p = argparse.ArgumentParser(description="Train RWKV Language Model")
    p.add_argument("--data",       default="data/input.txt", help="Path to text file")
    p.add_argument("--epochs",     type=int,   default=20)
    p.add_argument("--batch_size", type=int,   default=16)
    p.add_argument("--ctx_len",    type=int,   default=128)
    p.add_argument("--n_embd",     type=int,   default=128)
    p.add_argument("--n_layer",    type=int,   default=4)
    p.add_argument("--dropout",    type=float, default=0.1)
    p.add_argument("--lr",         type=float, default=3e-4)
    p.add_argument("--log_every",  type=int,   default=50)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
