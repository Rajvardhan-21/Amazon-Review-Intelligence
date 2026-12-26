"""Bidirectional LSTM sentiment classification pipeline using PyTorch.

Includes:
- Leak-free train-only vocabulary construction
- Padded numerical sequences with <PAD>=0, <UNK>=1
- Embedding + Bidirectional LSTM + Dropout + Dense classification head
- Class-weighted CrossEntropyLoss for imbalanced Amazon star ratings
- Train/validation split tracking best validation Macro F1 checkpoint
- Persistent save/load for instant inference & Prediction Comparison
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.config import MODELS_DIR
from backend.services.spark_pipeline import preprocess_text

CLASSES = ["Negative", "Neutral", "Positive"]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")

LSTM_MODEL_DIR = MODELS_DIR / "lstm_bilstm"
LSTM_WEIGHTS_PATH = LSTM_MODEL_DIR / "model.pt"
LSTM_META_PATH = LSTM_MODEL_DIR / "meta.json"

_CACHED_LSTM: Optional[Dict[str, Any]] = None


def lstm_is_saved() -> bool:
    return LSTM_WEIGHTS_PATH.exists() and LSTM_META_PATH.exists()


def _tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(preprocess_text(text).lower())


def _build_vocab(texts: List[str], max_vocab: int = 12000, min_freq: int = 2) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(_tokenize(t))
    vocab: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counts.most_common(max_vocab - 2):
        if freq < min_freq:
            break
        vocab[word] = len(vocab)
    return vocab


def _encode_batch(texts: List[str], vocab: Dict[str, int], max_len: int = 96) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    lengths = np.zeros(len(texts), dtype=np.int64)
    unk = vocab.get("<UNK>", 1)
    for i, txt in enumerate(texts):
        toks = [vocab.get(w, unk) for w in _tokenize(txt)[:max_len]]
        ln = max(1, len(toks))
        lengths[i] = ln
        if toks:
            arr[i, : len(toks)] = toks
    return arr, lengths


def _build_model_class():
    import torch
    import torch.nn as nn

    class AmazonBiLSTM(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            emb_dim: int = 96,
            hidden_dim: int = 96,
            dropout: float = 0.35,
            num_classes: int = 3,
        ):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            self.emb_dropout = nn.Dropout(dropout * 0.6)
            self.lstm = nn.LSTM(
                emb_dim,
                hidden_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, 64),
                nn.ReLU(),
                nn.Dropout(dropout * 0.7),
                nn.Linear(64, num_classes),
            )

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            mask = (input_ids != 0).unsqueeze(-1).float()
            emb = self.emb_dropout(self.embedding(input_ids))
            seq_out, _ = self.lstm(emb)
            # Masked mean pooling over non-padding tokens
            summed = (seq_out * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1.0)
            pooled = summed / denom
            return self.classifier(pooled)

    return AmazonBiLSTM


def train_and_evaluate_lstm(
    X_train_full: List[str],
    y_train_full: List[str],
    X_test: List[str],
    y_test: List[str],
    epochs: int = 4,
    batch_size: int = 64,
    max_len: int = 96,
    max_vocab: int = 12000,
    lr: float = 2.5e-3,
    progress_cb: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    """Train Bi-LSTM with validation split, save best checkpoint, and evaluate on shared test set."""
    global _CACHED_LSTM

    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if progress_cb:
        progress_cb(f"Preparing train/val splits & vocabulary on {device}...", 5)

    t0 = time.perf_counter()

    # Split training pool into train + validation (never touch shared X_test!)
    y_counts = Counter(y_train_full)
    strat = y_train_full if min(y_counts.values()) >= 2 and len(y_counts) >= 2 else None
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, random_state=42, stratify=strat
    )

    # Strict leak-free vocab built ONLY from X_tr
    vocab = _build_vocab(X_tr, max_vocab=max_vocab, min_freq=2)

    X_tr_arr, _ = _encode_batch(X_tr, vocab, max_len=max_len)
    X_val_arr, _ = _encode_batch(X_val, vocab, max_len=max_len)
    X_te_arr, _ = _encode_batch(X_test, vocab, max_len=max_len)

    y_tr_idx = np.array([LABEL_TO_IDX[c] for c in y_tr], dtype=np.int64)
    y_val_idx = np.array([LABEL_TO_IDX[c] for c in y_val], dtype=np.int64)

    # Inverse-frequency class weights for imbalanced Amazon star ratings
    class_freq = np.bincount(y_tr_idx, minlength=len(CLASSES)).astype(np.float32)
    class_weights = np.where(class_freq > 0, class_freq.sum() / (len(CLASSES) * np.maximum(class_freq, 1.0)), 1.0)
    # Dampen extreme weight swings slightly for smoother Macro F1
    class_weights = np.power(class_weights, 0.75)
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_arr), torch.tensor(y_tr_idx)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_tensor = torch.tensor(X_val_arr)
    test_tensor = torch.tensor(X_te_arr)

    AmazonBiLSTM = _build_model_class()
    model = AmazonBiLSTM(vocab_size=len(vocab), emb_dim=96, hidden_dim=96, dropout=0.35, num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_state = None
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)
        train_loss = running_loss / max(len(X_tr), 1)

        # Validation pass
        model.eval()
        val_preds: List[int] = []
        with torch.no_grad():
            for i in range(0, len(val_tensor), 256):
                logits = model(val_tensor[i : i + 256].to(device))
                val_preds.extend(logits.argmax(dim=1).cpu().tolist())
        val_f1 = float(f1_score(y_val_idx, val_preds, average="macro", zero_division=0))
        val_acc = float(np.mean(np.array(val_preds) == y_val_idx))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_acc": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if progress_cb:
            pct = 15 + int((epoch / epochs) * 70)
            progress_cb(
                f"LSTM Epoch {epoch}/{epochs} • loss={train_loss:.3f} • val_F1={val_f1*100:.1f}%",
                pct,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    train_time = time.perf_counter() - t0

    # Save trained checkpoint + vocab metadata for reuse
    LSTM_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(LSTM_WEIGHTS_PATH))
    meta = {
        "vocab": vocab,
        "max_len": max_len,
        "emb_dim": 96,
        "hidden_dim": 96,
        "dropout": 0.35,
        "classes": CLASSES,
        "device_trained": str(device),
        "train_samples": len(X_tr),
        "val_samples": len(X_val),
        "best_val_macro_f1": round(best_val_f1, 4),
        "epochs": epochs,
        "history": history,
    }
    LSTM_META_PATH.write_text(json.dumps(meta), encoding="utf-8")
    _CACHED_LSTM = {"model": model.cpu().eval(), "meta": meta}

    # Inference pass on EXACT shared test dataset
    if progress_cb:
        progress_cb(f"Evaluating Bi-LSTM on {len(X_test):,} shared test reviews...", 92)

    t1 = time.perf_counter()
    model.eval()
    test_preds_idx: List[int] = []
    with torch.no_grad():
        for i in range(0, len(test_tensor), 256):
            logits = model(test_tensor[i : i + 256])
            test_preds_idx.extend(logits.argmax(dim=1).tolist())
    infer_time = time.perf_counter() - t1

    y_pred = [CLASSES[i] for i in test_preds_idx]
    return {
        "y_pred": y_pred,
        "train_time_sec": round(train_time, 3),
        "inference_time_sec": round(infer_time, 3),
        "device": str(device),
        "vocab_size": len(vocab),
        "epochs": epochs,
        "best_val_macro_f1": round(best_val_f1, 4),
        "training_history": history,
        "saved_path": str(LSTM_WEIGHTS_PATH),
    }


def _load_lstm_for_inference() -> Optional[Dict[str, Any]]:
    global _CACHED_LSTM
    if _CACHED_LSTM is not None:
        return _CACHED_LSTM
    if not lstm_is_saved():
        return None
    import torch

    meta = json.loads(LSTM_META_PATH.read_text(encoding="utf-8"))
    AmazonBiLSTM = _build_model_class()
    model = AmazonBiLSTM(
        vocab_size=len(meta["vocab"]),
        emb_dim=meta.get("emb_dim", 96),
        hidden_dim=meta.get("hidden_dim", 96),
        dropout=meta.get("dropout", 0.35),
        num_classes=len(meta.get("classes", CLASSES)),
    )
    model.load_state_dict(torch.load(str(LSTM_WEIGHTS_PATH), map_location="cpu", weights_only=True))
    model.eval()
    _CACHED_LSTM = {"model": model, "meta": meta}
    return _CACHED_LSTM


def predict_lstm(text: str) -> Dict[str, Any]:
    """Run real inference using the saved trained Bi-LSTM checkpoint."""
    try:
        bundle = _load_lstm_for_inference()
    except ImportError:
        return {
            "available": False,
            "model_name": "LSTM (PyTorch Bi-LSTM)",
            "reason": "PyTorch (`torch`) is not installed.",
        }
    except Exception as exc:
        return {
            "available": False,
            "model_name": "LSTM (PyTorch Bi-LSTM)",
            "reason": f"Failed to load saved LSTM checkpoint: {exc}",
        }

    if bundle is None:
        return {
            "available": False,
            "model_name": "LSTM (PyTorch Bi-LSTM)",
            "reason": "LSTM model has not been trained yet. Enable 'Include LSTM' and run Train & Benchmark.",
        }

    import torch

    t0 = time.perf_counter()
    model = bundle["model"]
    meta = bundle["meta"]
    arr, _ = _encode_batch([text], meta["vocab"], max_len=meta.get("max_len", 96))
    with torch.no_grad():
        logits = model(torch.tensor(arr))
        probs = torch.softmax(logits, dim=1)[0].tolist()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    prob_map = {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))}
    best_idx = int(np.argmax(probs))
    return {
        "available": True,
        "model_name": "LSTM (PyTorch Bi-LSTM)",
        "predicted_label": CLASSES[best_idx],
        "confidence": round(float(probs[best_idx]), 4),
        "probabilities": prob_map,
        "execution_time_ms": round(elapsed_ms, 2),
        "trained_info": f"{meta.get('epochs', 4)} epochs • val F1 {meta.get('best_val_macro_f1', 0)*100:.1f}%",
    }
