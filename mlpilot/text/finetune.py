"""Fine-tune transformer text classifiers (BERT, RoBERTa, DistilBERT, DeBERTa, XLM-R, mBERT ...).

``fine_tune(texts, labels, model="multilingual")`` trains with Hugging Face ``Trainer``; ``lora=True``
trains LoRA adapters only (``pip install peft``), which fits large models on small GPUs. Multiclass
and multilabel are supported; the result has ``predict``, ``predict_proba``, ``evaluate`` and ``save``.

Model shortcuts: ``bert`` (bert-base-uncased), ``roberta`` (roberta-base), ``distilbert``
(distilbert-base-uncased), ``deberta`` (microsoft/deberta-v3-base), ``multilingual`` / ``xlm-r``
(xlm-roberta-base, 100 languages), ``mbert`` (bert-base-multilingual-cased), ``mdeberta``
(microsoft/mdeberta-v3-base), ``indic`` (ai4bharat/indic-bert), ``arabic`` (aubmindlab/bert-base-arabertv2),
``chinese`` (bert-base-chinese). Needs ``pip install transformers torch`` (``accelerate`` for Trainer).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODELS = {
    "bert": "bert-base-uncased", "roberta": "roberta-base", "distilbert": "distilbert-base-uncased",
    "deberta": "microsoft/deberta-v3-base", "multilingual": "xlm-roberta-base", "xlm-r": "xlm-roberta-base",
    "xlm-r-large": "xlm-roberta-large", "mbert": "bert-base-multilingual-cased",
    "distilmbert": "distilbert-base-multilingual-cased", "mdeberta": "microsoft/mdeberta-v3-base",
    "indic": "ai4bharat/indic-bert", "muril": "google/muril-base-cased", "arabic": "aubmindlab/bert-base-arabertv2",
    "chinese": "bert-base-chinese", "japanese": "cl-tohoku/bert-base-japanese-v3",
}
_LORA_TARGETS = {"bert": ["query", "value"], "roberta": ["query", "value"], "xlm-roberta": ["query", "value"],
                 "distilbert": ["q_lin", "v_lin"], "deberta": ["query_proj", "value_proj"], "deberta-v2": ["query_proj", "value_proj"]}


def _require():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise ImportError("fine_tune needs: pip install transformers torch accelerate (and peft for lora=True)") from exc


class FineTunedTextModel:
    def __init__(self, model, tokenizer, labels: list, *, multilabel: bool = False, max_length: int = 256, metrics=None):
        self.model, self.tokenizer, self.labels = model, tokenizer, list(labels)
        self.multilabel, self.max_length = multilabel, max_length
        self.metrics_ = metrics or {}

    def predict_proba(self, texts, *, batch_size: int = 32) -> np.ndarray:
        import torch
        texts = [texts] if isinstance(texts, str) else ["" if t is None else str(t) for t in texts]
        self.model.eval()
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[i:i + batch_size], truncation=True, max_length=self.max_length,
                                   padding=True, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                logits = self.model(**batch).logits
            probs = torch.sigmoid(logits) if self.multilabel else torch.softmax(logits, dim=-1)
            out.append(probs.cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, len(self.labels)))

    def predict(self, texts, *, threshold: float = 0.5) -> list:
        p = self.predict_proba(texts)
        if self.multilabel:
            return [[self.labels[j] for j in np.nonzero(row >= threshold)[0]] for row in p]
        return [self.labels[int(j)] for j in p.argmax(axis=1)]

    def evaluate(self, texts, labels) -> dict:
        from .metrics import classification_metrics
        return classification_metrics(list(labels) if not self.multilabel else [sorted(v) for v in labels],
                                      self.predict(texts))

    def save(self, path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "mlpilot_text.json").write_text(json.dumps({"labels": self.labels, "multilabel": self.multilabel,
                                                            "max_length": self.max_length, "metrics": self.metrics_},
                                                           ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path, *, device="auto") -> "FineTunedTextModel":
        _require()
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .embeddings import _device
        path = Path(path)
        meta = json.loads((path / "mlpilot_text.json").read_text(encoding="utf-8"))
        if (path / "adapter_config.json").exists():
            from peft import AutoPeftModelForSequenceClassification
            model = AutoPeftModelForSequenceClassification.from_pretrained(path)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(path)
        return cls(model.to(_device(device)), AutoTokenizer.from_pretrained(path), meta["labels"],
                   multilabel=meta["multilabel"], max_length=meta["max_length"], metrics=meta.get("metrics"))


def fine_tune(texts, labels, *, model: str = "multilingual", epochs: float = 3, learning_rate: float = 2e-5,
              batch_size: int = 16, max_length: int = 256, lora: bool = False, lora_r: int = 8, lora_alpha: int = 16,
              lora_dropout: float = 0.1, validation: float = 0.1, output_dir="mlpilot_finetune", seed: int = 0,
              device="auto", fp16: bool | None = None, **training_args) -> FineTunedTextModel:
    """Fine-tune a transformer classifier. ``labels``: one per text, or a list of labels per text (multilabel)."""
    _require()
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments,
                              set_seed)

    from .embeddings import _device
    set_seed(seed)
    name = MODELS.get(model, model)
    texts = ["" if t is None else str(t) for t in texts]
    labels = list(labels)
    multilabel = bool(labels) and isinstance(labels[0], (list, set, tuple))
    classes = sorted({c for v in labels for c in v}) if multilabel else sorted({str(v) for v in labels})
    index = {c: i for i, c in enumerate(classes)}
    targets: list = ([[1.0 if c in set(v) else 0.0 for c in classes] for v in labels] if multilabel
                     else [index[str(v)] for v in labels])
    tokenizer = AutoTokenizer.from_pretrained(name)
    net = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=len(classes), id2label=dict(enumerate(classes)), label2id=index,
        problem_type="multi_label_classification" if multilabel else "single_label_classification")
    if lora:
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as exc:
            raise ImportError("lora=True needs: pip install peft") from exc
        targets_modules = _LORA_TARGETS.get(getattr(net.config, "model_type", ""), None)
        net = get_peft_model(net, LoraConfig(task_type=TaskType.SEQ_CLS, r=lora_r, lora_alpha=lora_alpha,
                                             lora_dropout=lora_dropout, target_modules=targets_modules))

    class _Data(torch.utils.data.Dataset):
        def __init__(self, idx):
            self.idx = idx

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, i):
            j = self.idx[i]
            enc = tokenizer(texts[j], truncation=True, max_length=max_length)
            enc["labels"] = torch.tensor(targets[j], dtype=torch.float if multilabel else torch.long)
            return enc

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(texts))
    n_val = int(len(texts) * validation) if validation and len(texts) >= 20 else 0
    val_idx, train_idx = order[:n_val].tolist(), order[n_val:].tolist()
    use_fp16 = fp16 if fp16 is not None else (_device(device) == "cuda")
    args = TrainingArguments(output_dir=str(output_dir), num_train_epochs=epochs, learning_rate=learning_rate,
                             per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
                             seed=seed, fp16=use_fp16, report_to=[], save_strategy="no", logging_steps=50,
                             eval_strategy="epoch" if n_val else "no", **training_args)
    from transformers import DataCollatorWithPadding
    trainer = Trainer(model=net, args=args, train_dataset=_Data(train_idx),
                      eval_dataset=_Data(val_idx) if n_val else None, data_collator=DataCollatorWithPadding(tokenizer))
    trainer.train()
    result = FineTunedTextModel(net, tokenizer, classes, multilabel=multilabel, max_length=max_length)
    if n_val:
        result.metrics_ = result.evaluate([texts[i] for i in val_idx], [labels[i] for i in val_idx])
    return result
