"""DistilBERT (distilbert-base-uncased) fine-tuning & inference pipeline using Transformers + PyTorch.

Requirements satisfied:
- Loads pretrained tokenizer & AutoModelForSequenceClassification('distilbert-base-uncased', num_labels=3)
- Fine-tunes on real labelled Amazon review data (NEVER an untrained classification head!)
- Uses attention masks & dynamic padding
- Auto-detects GPU with clean CPU fallback
- Class-weighted CrossEntropyLoss + train/validation split tracking best checkpoint
- Saves fine-tuned model + tokenizer locally for instant reuse & Prediction Comparison
"""
from __future__ import annotations

import json
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from backend.config import MODELS_DIR
from backend.services.spark_pipeline import preprocess_text

CLASSES = ["Negative", "Neutral", "Positive"]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
MODEL_ID = "distilbert-base-uncased"

BERT_MODEL_DIR = MODELS_DIR / "distilbert_amazon"
BERT_META_PATH = BERT_MODEL_DIR / "meta.json"

_CACHED_BERT: Optional[Dict[str, Any]] = None


def distilbert_is_saved() -> bool:
    return (BERT_MODEL_DIR / "config.json").exists() and BERT_META_PATH.exists()


def _collate_fn(batch, tokenizer, max_length: int):
    import torch

    texts = [b[0] for b in batch]
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    if len(batch[0]) == 2 and batch[0][1] is not None:
        enc["labels"] = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return enc


def train_and_evaluate_distilbert(
    X_train_full: List[str],
    y_train_full: List[str],
    X_test: List[str],
    y_test: List[str],
    max_train_samples: int = 1200,
    epochs: int = 2,
    batch_size: int = 16,
    max_length: int = 128,
    lr: float = 3e-5,
    progress_cb: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    """Fine-tune distilbert-base-uncased on labelled Amazon reviews, save checkpoint, evaluate on shared test set."""
    global _CACHED_BERT

    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if progress_cb:
        progress_cb(f"Loading pretrained '{MODEL_ID}' tokenizer & weights on {device}...", 5)

    t0 = time.perf_counter()

    # Cap fine-tune subset on CPU so training completes cleanly without freezing laptops
    if len(X_train_full) > max_train_samples:
        counts_all = Counter(y_train_full)
        strat_all = y_train_full if min(counts_all.values()) >= 2 and len(counts_all) >= 2 else None
        # Stratified sample preserving minority Negative & Neutral reviews
        X_sub, _, y_sub, _ = train_test_split(
            X_train_full, y_train_full, train_size=max_train_samples, random_state=42, stratify=strat_all
        )
    else:
        X_sub, y_sub = list(X_train_full), list(y_train_full)

    # Train/Validation split (never touches shared X_test!)
    counts_sub = Counter(y_sub)
    strat_sub = y_sub if min(counts_sub.values()) >= 2 and len(counts_sub) >= 2 else None
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_sub, y_sub, test_size=0.15, random_state=42, stratify=strat_sub
    )

    X_tr_clean = [preprocess_text(t) for t in X_tr]
    X_val_clean = [preprocess_text(t) for t in X_val]
    X_test_clean = [preprocess_text(t) for t in X_test]

    y_tr_idx = [LABEL_TO_IDX[c] for c in y_tr]
    y_val_idx = [LABEL_TO_IDX[c] for c in y_val]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(CLASSES),
        id2label={i: c for i, c in enumerate(CLASSES)},
        label2id=LABEL_TO_IDX,
    )

    # On CPU, freeze lower 4 transformer layers & fine-tune top 2 encoder layers + pre_classifier + classifier
    # (dramatically faster CPU fine-tuning while achieving strong domain-adapted sentiment!)
    if device.type == "cpu":
        for name, param in model.named_parameters():
            if any(k in name for k in ["transformer.layer.0.", "transformer.layer.1.", "transformer.layer.2.", "transformer.layer.3.", "embeddings."]):
                param.requires_grad = False
        trainable_mode = "Top 2 transformer layers + classification head (CPU optimized)"
    else:
        trainable_mode = "Full model fine-tuning (GPU)"

    model.to(device)

    # Class-weighted loss for imbalanced Amazon star ratings
    class_freq = np.bincount(y_tr_idx, minlength=len(CLASSES)).astype(np.float32)
    weights = np.where(class_freq > 0, class_freq.sum() / (len(CLASSES) * np.maximum(class_freq, 1.0)), 1.0)
    weights = np.power(weights, 0.7)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr if device.type == "cuda" else 5e-5, weight_decay=0.01)

    train_data = list(zip(X_tr_clean, y_tr_idx))
    val_data = list(zip(X_val_clean, y_val_idx))
    test_data = list(zip(X_test_clean, [None] * len(X_test_clean)))

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, collate_fn=lambda b: _collate_fn(b, tokenizer, max_length)
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size * 2, shuffle=False, collate_fn=lambda b: _collate_fn(b, tokenizer, max_length)
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size * 2, shuffle=False, collate_fn=lambda b: _collate_fn(b, tokenizer, max_length)
    )

    total_steps = max(1, len(train_loader) * epochs)
    step_done = 0
    best_val_f1 = -1.0
    best_state = None
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            running_loss += float(loss.item()) * len(labels)
            step_done += 1
            if progress_cb and (step_done % 4 == 0 or step_done == total_steps):
                pct = 15 + int((step_done / total_steps) * 68)
                progress_cb(
                    f"Fine-tuning DistilBERT • Epoch {epoch}/{epochs} • Step {step_done}/{total_steps}",
                    pct,
                )

        train_loss = running_loss / max(len(train_data), 1)

        # Validation pass
        model.eval()
        val_preds: List[int] = []
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                val_preds.extend(outputs.logits.argmax(dim=1).cpu().tolist())

        val_f1 = float(f1_score(y_val_idx, val_preds, average="macro", zero_division=0))
        val_acc = float(np.mean(np.array(val_preds) == np.array(y_val_idx)))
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

    if best_state is not None:
        model.load_state_dict(best_state)
    train_time = time.perf_counter() - t0

    # Save fine-tuned model + tokenizer locally so we never retrain unnecessarily
    BERT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.cpu().save_pretrained(str(BERT_MODEL_DIR))
    tokenizer.save_pretrained(str(BERT_MODEL_DIR))
    meta = {
        "model_id": MODEL_ID,
        "trainable_mode": trainable_mode,
        "max_length": max_length,
        "classes": CLASSES,
        "device_trained": str(device),
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "epochs": epochs,
        "best_val_macro_f1": round(best_val_f1, 4),
        "history": history,
    }
    BERT_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _CACHED_BERT = {"model": model.eval(), "tokenizer": tokenizer, "meta": meta}

    # Evaluation pass on EXACT shared test set
    if progress_cb:
        progress_cb(f"Evaluating fine-tuned DistilBERT on {len(X_test):,} shared test reviews...", 92)

    t1 = time.perf_counter()
    model.to(device).eval()
    test_preds_idx: List[int] = []
    with torch.no_grad():
        for batch in test_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            test_preds_idx.extend(outputs.logits.argmax(dim=1).cpu().tolist())
    infer_time = time.perf_counter() - t1
    model.cpu()

    y_pred = [CLASSES[i] for i in test_preds_idx]
    return {
        "y_pred": y_pred,
        "train_time_sec": round(train_time, 3),
        "inference_time_sec": round(infer_time, 3),
        "device": str(device),
        "trainable_mode": trainable_mode,
        "train_samples_used": len(train_data),
        "epochs": epochs,
        "best_val_macro_f1": round(best_val_f1, 4),
        "training_history": history,
        "saved_path": str(BERT_MODEL_DIR),
    }


def _load_bert_for_inference() -> Optional[Dict[str, Any]]:
    global _CACHED_BERT
    if _CACHED_BERT is not None:
        return _CACHED_BERT
    if not distilbert_is_saved():
        return None
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    meta = json.loads(BERT_META_PATH.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(BERT_MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(BERT_MODEL_DIR))
    model.eval()
    _CACHED_BERT = {"model": model, "tokenizer": tokenizer, "meta": meta}
    return _CACHED_BERT


def predict_distilbert(text: str) -> Dict[str, Any]:
    """Run real inference using the locally fine-tuned DistilBERT checkpoint."""
    try:
        bundle = _load_bert_for_inference()
    except ImportError:
        return {
            "available": False,
            "model_name": "DistilBERT (distilbert-base-uncased)",
            "reason": "Transformers / PyTorch not installed.",
        }
    except Exception as exc:
        return {
            "available": False,
            "model_name": "DistilBERT (distilbert-base-uncased)",
            "reason": f"Failed to load saved DistilBERT model: {exc}",
        }

    if bundle is None:
        return {
            "available": False,
            "model_name": "DistilBERT (distilbert-base-uncased)",
            "reason": "DistilBERT has not been fine-tuned yet. Enable 'Include DistilBERT' and run Train & Benchmark.",
        }

    import torch

    t0 = time.perf_counter()
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    meta = bundle["meta"]
    enc = tokenizer(
        preprocess_text(text),
        padding=True,
        truncation=True,
        max_length=meta.get("max_length", 128),
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        probs = torch.softmax(logits, dim=1)[0].tolist()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    prob_map = {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))}
    best_idx = int(np.argmax(probs))
    return {
        "available": True,
        "model_name": "DistilBERT (fine-tuned)",
        "predicted_label": CLASSES[best_idx],
        "confidence": round(float(probs[best_idx]), 4),
        "probabilities": prob_map,
        "execution_time_ms": round(elapsed_ms, 2),
        "trained_info": f"{meta.get('epochs', 2)} epochs • {meta.get('train_samples', 0)} train • val F1 {meta.get('best_val_macro_f1', 0)*100:.1f}%",
    }
