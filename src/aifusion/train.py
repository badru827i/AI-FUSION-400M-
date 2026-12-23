"""Training entry point.

Only the tiny synthetic smoke test is executable today. The full training
pipeline intentionally fails before allocating the target model because the
tokenizer, real dataset pipeline, optimizer loop, and validation are unfinished.
"""
import argparse
from pathlib import Path

import torch
import yaml

from src.aifusion.model import AIFusionLM, ModelConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    torch.manual_seed(int(raw.get("project", {}).get("seed", 42)))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.smoke_test:
        # Tiny synthetic configuration: verifies forward + backward only.
        cfg = ModelConfig(
            vocab_size=128, hidden_size=64, num_layers=2,
            num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=128, max_seq_len=16, dropout=0.0,
        )
        model = AIFusionLM(cfg).to(device)
        batch = torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len), device=device)
        result = model(batch, labels=batch)
        if result["loss"] is None or not torch.isfinite(result["loss"]):
            raise RuntimeError("Smoke test produced an invalid loss.")
        result["loss"].backward()
        print(f"Device: {device}")
        print("Smoke test passed with a tiny synthetic model.")
        print("This does not train or validate the target model.")
        return

    # Parse and validate the target config without allocating hundreds of
    # millions of parameters before checking training readiness.
    cfg = ModelConfig(**raw["model"])
    data_cfg = raw["data"]
    train_path = Path(data_cfg["train_file"])
    validation_path = Path(data_cfg["validation_file"])

    missing = [str(path) for path in (train_path, validation_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Training data is not ready. Missing file(s): "
            + ", ".join(missing)
            + ". Prepare licensed JSONL data and a tokenizer first."
        )

    raise NotImplementedError(
        "Full training is not implemented. The repository still needs a "
        "versioned tokenizer, tokenized/packed dataset, optimizer and scheduler, "
        "checkpointing, validation metrics, and a measured hardware memory plan. "
        "No target model was allocated and no training was started."
    )


if __name__ == "__main__":
    main()
