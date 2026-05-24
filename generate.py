"""
Text generation with RWKV
Usage: python generate.py --prompt "Once upon" --tokens 200
"""

import argparse
import torch
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from src.rwkv_model import RWKVLanguageModel, RWKVConfig
from src.dataset import CharTokenizer


def generate(args):
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CharTokenizer.load(args.tokenizer)

    ckpt   = torch.load(args.checkpoint, map_location=device)
    config = RWKVConfig(**ckpt["config"])
    model  = RWKVLanguageModel(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded model — epoch {ckpt['epoch']} | val_loss {ckpt['val_loss']:.4f}")

    ids = tokenizer.encode(args.prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=args.tokens, temperature=args.temperature)

    print("\n" + "="*60)
    print(tokenizer.decode(out[0].tolist()))
    print("="*60)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt",      default="The ")
    p.add_argument("--tokens",      type=int,   default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--checkpoint",  default="checkpoints/best_model.pt")
    p.add_argument("--tokenizer",   default="tokenizer.json")
    return p.parse_args()


if __name__ == "__main__":
    generate(parse_args())