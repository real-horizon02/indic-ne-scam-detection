"""
src/models_cnn.py — Character-level CNN classifier.
"""
import os, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from src.config import (
    CNN_CHAR_EMB_DIM, CNN_CHANNELS, CNN_KERNELS,
    CNN_MAX_CHARS, CNN_BATCH, CNN_EPOCHS, CNN_LR, SEEDS,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Vocabulary ────────────────────────────────────────────────────────────────

class CharVocab:
    PAD = 0
    UNK = 1

    def __init__(self):
        self.char2idx = {"<PAD>": self.PAD, "<UNK>": self.UNK}

    def build(self, texts):
        chars = set()
        for t in texts:
            chars.update(str(t))
        for c in sorted(chars):
            if c not in self.char2idx:
                self.char2idx[c] = len(self.char2idx)
        self.idx2char = {v: k for k, v in self.char2idx.items()}

    def encode(self, text, max_len=CNN_MAX_CHARS):
        ids = [self.char2idx.get(c, self.UNK) for c in str(text)[:max_len]]
        ids = ids + [self.PAD] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.char2idx)


# ─── Dataset ───────────────────────────────────────────────────────────────────

class CharDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=CNN_MAX_CHARS):
        encoded = [vocab.encode(t, max_len) for t in texts]
        self.x = torch.tensor(encoded, dtype=torch.long)
        self.y = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ─── Model ─────────────────────────────────────────────────────────────────────

class CharCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=CNN_CHAR_EMB_DIM,
                 n_channels=CNN_CHANNELS, kernel_sizes=CNN_KERNELS,
                 max_len=CNN_MAX_CHARS, n_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, n_channels, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(n_channels * len(kernel_sizes), n_classes)

    def forward(self, x):
        # x: (B, L)
        e = self.embedding(x).permute(0, 2, 1)  # (B, emb_dim, L)
        pooled = []
        for conv in self.convs:
            c = torch.relu(conv(e))              # (B, C, L-k+1)
            p = c.max(dim=2).values              # (B, C)
            pooled.append(p)
        cat = torch.cat(pooled, dim=1)           # (B, C*K)
        cat = self.dropout(cat)
        return self.fc(cat)                      # (B, 2)


# ─── Trainer ───────────────────────────────────────────────────────────────────

class CharCNNModel:
    def __init__(self, seed: int = 42):
        self.seed  = seed
        self.vocab = None
        self.model = None
        self.device = get_device()

    def fit(self, texts_train, y_train, texts_val, y_val):
        from sklearn.metrics import f1_score as skf1
        set_seed(self.seed)
        self.vocab = CharVocab()
        self.vocab.build(texts_train)

        train_ds = CharDataset(texts_train, y_train, self.vocab)
        val_ds   = CharDataset(texts_val,   y_val,   self.vocab)
        train_dl = DataLoader(train_ds, batch_size=CNN_BATCH, shuffle=True,
                              num_workers=0, pin_memory=True)
        val_dl   = DataLoader(val_ds,   batch_size=CNN_BATCH, shuffle=False,
                              num_workers=0, pin_memory=True)

        self.model = CharCNN(len(self.vocab)).to(self.device)
        optimizer  = torch.optim.Adam(self.model.parameters(), lr=CNN_LR)
        criterion  = nn.CrossEntropyLoss()

        best_f1, best_state = -1, None
        self.history = []
        for epoch in range(CNN_EPOCHS):
            self.model.train()
            for xb, yb in train_dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model(xb)
                loss   = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            # Validation
            self.model.eval()
            val_preds, val_true = [], []
            with torch.no_grad():
                for xb, yb in val_dl:
                    xb = xb.to(self.device)
                    logits = self.model(xb)
                    val_preds.extend(logits.argmax(dim=1).cpu().numpy())
                    val_true.extend(yb.numpy())
            vf1 = skf1(val_true, val_preds, average="macro", zero_division=0)
            self.history.append({"epoch": epoch + 1, "val_macro_f1": vf1})
            if vf1 > best_f1:
                best_f1   = vf1
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

        self.model.load_state_dict(best_state)

    def _encode_batch(self, texts, batch_size=CNN_BATCH):
        ds = CharDataset(texts, [0] * len(texts), self.vocab)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        all_logits = []
        self.model.eval()
        with torch.no_grad():
            for xb, _ in dl:
                xb = xb.to(self.device)
                all_logits.append(self.model(xb).cpu().numpy())
        return np.vstack(all_logits)

    def predict(self, texts):
        logits = self._encode_batch(texts)
        return logits.argmax(axis=1)

    def predict_proba(self, texts):
        logits = self._encode_batch(texts)
        probs  = torch.softmax(torch.tensor(logits), dim=1).numpy()
        return probs[:, 1]

