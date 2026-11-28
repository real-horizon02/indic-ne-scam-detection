"""
src/models_transformer.py — HuggingFace Trainer-based fine-tuning
for MuRIL, IndicBERTv2 and XLM-R.
"""
import os, json
import numpy as np
import torch
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding,
)
from datasets import Dataset as HFDataset
from sklearn.metrics import f1_score as skf1
from src.config import (
    TRANSFORMER_MODELS, TRANS_MAX_LEN, TRANS_BATCH, TRANS_LR,
    TRANS_WARMUP_FRAC, TRANS_WD, TRANS_GRAD_CLIP, TRANS_EPOCHS,
    TRANS_BF16, MODELS_DIR,
)


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"macro_f1": skf1(labels, preds, average="macro", zero_division=0)}


class TransformerModel:
    def __init__(self, name: str, seed: int = 42):
        """
        name : key in TRANSFORMER_MODELS dict (e.g. 'muril', 'indicbert', 'xlmr')
        """
        self.name       = name
        self.model_id   = TRANSFORMER_MODELS[name]
        self.seed       = seed
        self.tokenizer  = None
        self.model      = None
        self.log_history = []

    def _tokenize(self, texts, labels=None):
        enc = self.tokenizer(
            list(texts),
            truncation=True,
            max_length=TRANS_MAX_LEN,
            padding=False,
        )
        data = dict(enc)
        if labels is not None:
            data["labels"] = list(labels)
        return HFDataset.from_dict(data)

    def fit(self, texts_train, y_train, texts_val, y_val,
            output_subdir: str = "tmp"):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id, num_labels=2, local_files_only=True,
        )

        train_ds = self._tokenize(texts_train, y_train)
        val_ds   = self._tokenize(texts_val,   y_val)

        n_train_steps = (len(train_ds) // TRANS_BATCH + 1) * TRANS_EPOCHS
        warmup_steps  = int(n_train_steps * TRANS_WARMUP_FRAC)

        out_dir = os.path.join(MODELS_DIR, self.name, output_subdir)
        os.makedirs(out_dir, exist_ok=True)

        collator = DataCollatorWithPadding(self.tokenizer)
        args = TrainingArguments(
            output_dir=out_dir,
            num_train_epochs=TRANS_EPOCHS,
            per_device_train_batch_size=TRANS_BATCH,
            per_device_eval_batch_size=TRANS_BATCH * 2,
            learning_rate=TRANS_LR,
            weight_decay=TRANS_WD,
            warmup_steps=warmup_steps,
            max_grad_norm=TRANS_GRAD_CLIP,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            bf16=TRANS_BF16 and torch.cuda.is_available(),
            seed=self.seed,
            data_seed=self.seed,
            report_to="none",
            logging_steps=50,
        )
        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=collator,
            compute_metrics=_compute_metrics,
        )
        trainer.train()
        self.log_history = trainer.state.log_history

        # Save log history
        log_path = os.path.join(out_dir, "log_history.json")
        with open(log_path, "w") as f:
            json.dump(self.log_history, f, indent=2)

    def predict(self, texts):
        return (self.predict_proba(texts) >= 0.5).astype(int)

    def predict_proba(self, texts):
        self.model.eval()
        device = next(self.model.parameters()).device
        all_probs = []
        batch_size = TRANS_BATCH * 2
        for i in range(0, len(texts), batch_size):
            batch_texts = list(texts[i:i + batch_size])
            enc = self.tokenizer(
                batch_texts,
                truncation=True,
                max_length=TRANS_MAX_LEN,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
        return np.array(all_probs)

