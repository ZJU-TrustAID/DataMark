"""Fine-tune a Hugging Face model on DataMark training data."""

from __future__ import annotations

import math
from pathlib import Path

from ._artifacts import (CHECKPOINT_METADATA, TrainingDataset, TrainingResult,
                         save_directory, write_object)
from .devices import full_optimizer, resolve_runtime_device
from ._model import load_model, resolve_checkpoint
from .model_paths import repo_parts
from .real.methods import REAL_METHODS
from .real.stages import require_compatible_tokenizer, train_model


class WatermarkTrainer:
    """Train on a prepared corpus and save a directly loadable checkpoint."""

    def __init__(self, *, model: str | Path, device: str = "cpu", dtype: str = "auto",
                 finetune: str | None = None, optimizer: str | None = None,
                 gradient_checkpointing: bool = False, lora_r: int = 16,
                 lora_alpha: int = 32, lora_dropout: float = 0.05):
        if finetune not in (None, "full", "lora"):
            raise ValueError("finetune must be full or lora")
        if optimizer not in (None, "adamw", "adamw8bit"):
            raise ValueError("optimizer must be adamw or adamw8bit")
        if any(type(value) is not int or value < 1 for value in (lora_r, lora_alpha)):
            raise ValueError("lora_r and lora_alpha must be positive integers")
        if not 0 <= lora_dropout < 1:
            raise ValueError("lora_dropout must be in [0, 1)")
        self.model, self.device, self.dtype = model, device, dtype
        self.finetune, self.optimizer = finetune, optimizer
        self.model_options = {"gradient_checkpointing": gradient_checkpointing,
                              "lora_r": lora_r, "lora_alpha": lora_alpha,
                              "lora_dropout": lora_dropout}

    def train(self, *, dataset: TrainingDataset | str | Path, output_dir: str | Path,
              epochs: int = 3, lr: float = 1e-4, batch_size: int = 1,
              grad_accum: int = 1, max_length: int = 512, weight_decay: float = 0.01,
              seed: int = 42, log_fn=None) -> TrainingResult:
        data = TrainingDataset.load(dataset) if isinstance(dataset, (str, Path)) else dataset
        if not isinstance(data, TrainingDataset) or data.method not in REAL_METHODS or not data.texts:
            raise ValueError("Expected a non-empty DataMark TrainingDataset")
        expected_protocol = "mixed_lm_completion" if data.method == "trigger_behavior" else None
        if (data.training_protocol != expected_protocol
                or (not data.training_protocol and data.auxiliary_pairs)):
            raise ValueError(f"Unexpected training protocol for {data.method}")
        if data.method == "token_statistics" and not data.tokenizer_identity:
            raise ValueError("Token Statistics training data must include the rewrite tokenizer identity")
        for name, value, minimum in (("epochs", epochs, 1), ("batch_size", batch_size, 1),
                                      ("grad_accum", grad_accum, 1), ("max_length", max_length, 2),
                                      ("seed", seed, 0)):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer ≥ {minimum}")
        if not math.isfinite(lr) or lr <= 0 or not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("lr must be positive and weight_decay non-negative, both finite")
        finetune = self.finetune or ("full" if data.method == "token_statistics" else "lora")
        if data.method == "token_statistics" and finetune != "full":
            raise ValueError("Token Statistics requires full-parameter fine-tuning")
        output_dir = Path(output_dir)
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        base = resolve_checkpoint(self.model, log_fn)
        if (base / "adapter_config.json").exists():
            raise ValueError("Training requires a base or full model checkpoint directory")
        runtime = {"model": {"device": self.device}}
        resolve_runtime_device(runtime)
        device = runtime["model"]["device"]
        optimizer = self.optimizer or (full_optimizer(device) if data.method == "token_statistics" else "adamw")
        lm = load_model(base, device=device, dtype=self.dtype, seed=seed, finetune=finetune,
                        optimizer=optimizer, **self.model_options)
        try:
            if data.tokenizer_identity:
                require_compatible_tokenizer(data.tokenizer_identity, lm.tokenizer_identity())
            stats = train_model(lm, list(data.texts), list(data.auxiliary_pairs), data.training_protocol,
                                epochs=epochs, lr=lr, batch_size=batch_size, grad_accum=grad_accum,
                                max_length=max_length, weight_decay=weight_decay, seed=seed, log_fn=log_fn)
            if not stats["steps"]:
                raise ValueError("No training steps ran. Check the tokenized training inputs")

            def write(staging):
                lm.model.save_pretrained(staging, safe_serialization=True)
                lm.tokenizer.save_pretrained(staging)
                is_repo = (isinstance(self.model, str) and repo_parts(self.model)
                           and not Path(self.model).expanduser().is_dir())
                write_object(staging / CHECKPOINT_METADATA, {
                    "format": "datamark-checkpoint-v1", "finetune": finetune,
                    "base_model": str(base) if finetune == "lora" else None,
                    "base_repo": self.model if finetune == "lora" and is_repo else None,
                })

            checkpoint = save_directory(output_dir, write).resolve()
            return TrainingResult(checkpoint, stats)
        finally:
            lm.close()
