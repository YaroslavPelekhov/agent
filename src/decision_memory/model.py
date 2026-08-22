from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

from .environment import generate_descriptive_pairs, generate_utility_pairs


class PairCrossEncoder(nn.Module):
    """Small transformer trained on one explicitly declared pairwise objective."""

    def __init__(self, base_model: str):
        super().__init__()
        self.base_model_name = base_model
        self.encoder = AutoModel.from_pretrained(base_model)
        hidden = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = output.last_hidden_state[:, 0]
        return self.head(self.dropout(pooled))


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tokenize_pairs(tokenizer, queries, memories, max_length: int):
    return tokenizer(
        list(queries),
        list(memories),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def train_or_load(
    output_dir: Path,
    base_model: str,
    n_train: int,
    n_validation: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    max_length: int,
    objective: str = "utility",
    force: bool = False,
) -> tuple[PairCrossEncoder, object, dict]:
    if objective not in {"utility", "descriptive"}:
        raise ValueError("objective must be 'utility' or 'descriptive'")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / f"{objective}_cross_encoder.pt"
    metadata_path = output_dir / f"training_metrics_{objective}.json"
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = PairCrossEncoder(base_model)
    device = default_device()

    if checkpoint.exists() and metadata_path.exists() and not force:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device).eval()
        return model, tokenizer, json.loads(metadata_path.read_text(encoding="utf-8"))

    pair_generator = (
        generate_utility_pairs if objective == "utility" else generate_descriptive_pairs
    )
    train_q, train_m, train_y = pair_generator(1701, n_train)
    val_q, val_m, val_y = pair_generator(2701, n_validation)
    train_tokens = _tokenize_pairs(tokenizer, train_q, train_m, max_length)
    val_tokens = _tokenize_pairs(tokenizer, val_q, val_m, max_length)

    train_ds = TensorDataset(
        train_tokens["input_ids"], train_tokens["attention_mask"], torch.from_numpy(train_y)
    )
    val_ds = TensorDataset(
        val_tokens["input_ids"], val_tokens["attention_mask"], torch.from_numpy(val_y)
    )
    training_seed = 3101 if objective == "utility" else 3102
    torch.manual_seed(training_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_seed)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    loader_generator = torch.Generator().manual_seed(training_seed)
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=loader_generator
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2)

    counts = np.bincount(train_y, minlength=2)
    weights = torch.tensor(len(train_y) / (2.0 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    model.to(device)

    history: list[dict] = []
    best_accuracy = -1.0
    best_state = None
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.detach()) * len(labels)

        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        with torch.inference_mode():
            for input_ids, attention_mask, labels in val_loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)
                logits = model(input_ids, attention_mask)
                val_loss += float(criterion(logits, labels)) * len(labels)
                correct += int((logits.argmax(-1) == labels).sum())
                total += len(labels)
        accuracy = correct / total
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss / len(train_ds),
            "validation_loss": val_loss / len(val_ds),
            "validation_accuracy": accuracy,
        }
        history.append(row)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device).eval()
    metadata = {
        "objective": objective,
        "base_model": base_model,
        "train_examples": n_train,
        "validation_examples": n_validation,
        "positive_rate_train": float(train_y.mean()),
        "best_validation_accuracy": best_accuracy,
        "training_seed": training_seed,
        "train_wording": "coded convention templates",
        "evaluation_wording": "held-out uncoded convention templates",
        "history": history,
        "device": str(device),
    }
    torch.save(best_state, checkpoint)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    tokenizer.save_pretrained(output_dir / "tokenizer")
    return model, tokenizer, metadata


@torch.inference_mode()
def score_pairs(
    model: PairCrossEncoder,
    tokenizer,
    queries: list[str],
    memories: list[str],
    max_length: int,
    batch_size: int = 256,
) -> np.ndarray:
    if not queries:
        return np.empty(0, dtype=np.float32)
    device = next(model.parameters()).device
    scores: list[np.ndarray] = []
    for start in range(0, len(queries), batch_size):
        stop = start + batch_size
        tokens = tokenizer(
            queries[start:stop],
            memories[start:stop],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        logits = model(
            tokens["input_ids"].to(device), tokens["attention_mask"].to(device)
        )
        scores.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(scores)


class SemanticEncoder:
    """Frozen pretrained transformer used by the semantic baseline."""

    def __init__(self, base_model: str):
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.model = AutoModel.from_pretrained(base_model).to(default_device()).eval()

    @torch.inference_mode()
    def encode(self, texts: Iterable[str], max_length: int, batch_size: int = 128) -> np.ndarray:
        texts = list(texts)
        vectors: list[np.ndarray] = []
        device = next(self.model.parameters()).device
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            mask = tokens["attention_mask"].to(device)
            hidden = self.model(
                input_ids=tokens["input_ids"].to(device), attention_mask=mask
            ).last_hidden_state
            weights = mask.unsqueeze(-1)
            pooled = (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            vectors.append(pooled.cpu().numpy())
        return np.concatenate(vectors)
