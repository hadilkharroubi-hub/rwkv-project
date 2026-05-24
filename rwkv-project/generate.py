"""
Text generation with a trained RWKV model
-------------------------------------------
Usage:
    python generate.py --prompt "Once upon a time" --tokens 200
"""

import argparse
import torch

from src.rwkv_model import RWKVLanguageModel, RWKVConfig
from src.dataset import CharTokenizer


def generate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load tokenizer
    tokenizer = CharTokenizer.load(args.tokenizer)

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    config = RWKVConfig(**ckpt["config"])
    model  = RWKVLanguageModel(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded model from epoch {ckpt['epoch']} | val_loss {ckpt['val_loss']:.4f}")

    # Encode prompt
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        print("Prompt contains unknown characters, using empty context.")
        prompt_ids = [0]

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Generate
    output = model.generate(idx, max_new_tokens=args.tokens, temperature=args.temperature)
    text   = tokenizer.decode(output[0].tolist())

    print("\n" + "="*60)
    print(text)
    print("="*60)


def parse_args():
    p = argparse.ArgumentParser(description="Generate text with RWKV")
    p.add_argument("--prompt",      default="The ",            help="Seed text")
    p.add_argument("--tokens",      type=int,   default=200,   help="Number of tokens to generate")
    p.add_argument("--temperature", type=float, default=0.8,   help="Sampling temperature")
    p.add_argument("--checkpoint",  default="checkpoints/best_model.pt")
    p.add_argument("--tokenizer",   default="tokenizer.json")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate(args)
