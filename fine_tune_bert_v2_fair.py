"""
fine_tune_bert_v2_fair.py
=========================
Réentraîne BERT-base sur le MÊME corpus que DeBERTa-v3
CONDITIONS IDENTIQUES pour comparaison équitable :
  - Corpus       : data/gum_scidtb_cleaned.json (20,445 paires, 22 classes)
  - Weighted loss : oui (même formule que DeBERTa)
  - Early stopping: oui, sur F1-macro, patience=3
  - Split         : 80/10/10, seed=42, stratifié
  - Max length    : 128
  - LR            : 2e-5
  - Batch effectif: 32 (16 × grad_accum=2)
  - Epochs max    : 10
"""

import os
import json
import torch
import numpy as np
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    get_cosine_schedule_with_warmup
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, f1_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION — identique à DeBERTa sauf MODEL_NAME
# ============================================================================

CONFIG = {
    'DATA_FILE':   'data/gum_scidtb_cleaned.json',
    'OUTPUT_DIR':  'bert_rst_v2_fair_model',

    'MODEL_NAME':  'bert-base-uncased',
    'MAX_LENGTH':  128,

    # Batch effectif = 32 via gradient accumulation
    'BATCH_SIZE':       16,
    'GRAD_ACCUM':        2,
    'EPOCHS':           10,
    'PATIENCE':          3,       # early stopping sur F1-macro
    'LEARNING_RATE':   2e-5,
    'WEIGHT_DECAY':    0.01,
    'WARMUP_RATIO':    0.10,      # 10% warmup comme DeBERTa
    'MAX_GRAD_NORM':    1.0,

    'TRAIN_SIZE': 0.8,
    'VAL_SIZE':   0.1,
    'TEST_SIZE':  0.1,
    'SEED':        42,

    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu'
}

# ============================================================================
# DATASET
# ============================================================================

class RSTDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids':      encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label':          torch.tensor(self.labels[idx], dtype=torch.long)
        }

# ============================================================================
# WEIGHTED LOSS — même formule que DeBERTa : w_r = N / (C * n_r)
# ============================================================================

def compute_class_weights(encoded_labels, num_classes, device):
    counts = Counter(encoded_labels)
    N = len(encoded_labels)
    C = num_classes
    weights = torch.zeros(C)
    for r in range(C):
        n_r = counts.get(r, 1)
        weights[r] = N / (C * n_r)
    return weights.to(device)

# ============================================================================
# TRAIN / EVAL
# ============================================================================

def train_epoch(model, dataloader, optimizer, scheduler,
                criterion, device, grad_accum):
    model.train()
    total_loss   = 0
    predictions  = []
    true_labels  = []
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(dataloader, desc="Training")):
        input_ids      = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels         = batch['label'].to(device)

        outputs = model(input_ids=input_ids,
                        attention_mask=attention_mask)
        loss = criterion(outputs.logits, labels) / grad_accum
        loss.backward()

        if (step + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum
        preds = torch.argmax(outputs.logits, dim=1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())

    return (total_loss / len(dataloader),
            accuracy_score(true_labels, predictions))


def evaluate(model, dataloader, criterion, device):
    model.eval()
    predictions = []
    true_labels = []
    total_loss  = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels         = batch['label'].to(device)

            outputs = model(input_ids=input_ids,
                            attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(outputs.logits, dim=1)
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())

    return (predictions, true_labels,
            total_loss / len(dataloader),
            accuracy_score(true_labels, predictions),
            f1_score(true_labels, predictions, average='weighted'),
            f1_score(true_labels, predictions, average='macro'))

# ============================================================================
# MAIN
# ============================================================================

def main():
    torch.manual_seed(CONFIG['SEED'])
    np.random.seed(CONFIG['SEED'])

    print("=" * 70)
    print("  BERT-base — CONDITIONS IDENTIQUES À DeBERTa-v3")
    print("  Corpus : gum_scidtb_cleaned.json (20,445 paires, 22 classes)")
    print("=" * 70)
    print(f"  Device      : {CONFIG['DEVICE']}")
    print(f"  Batch eff.  : {CONFIG['BATCH_SIZE']} × {CONFIG['GRAD_ACCUM']} = "
          f"{CONFIG['BATCH_SIZE']*CONFIG['GRAD_ACCUM']}")
    print(f"  Epochs max  : {CONFIG['EPOCHS']}  (early stop patience={CONFIG['PATIENCE']})")
    print(f"  Weighted CE : oui  (w_r = N / (C × n_r))")

    # ── Données ──────────────────────────────────────────────────────────────
    print("\n📚 Chargement du corpus...")
    with open(CONFIG['DATA_FILE'], 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"   ✓ {len(data):,} paires chargées")

    texts  = [f"{item['edu1']} [SEP] {item['edu2']}" for item in data]
    labels = [item['relation'] for item in data]

    # ── Encodage labels ───────────────────────────────────────────────────────
    print("\n🔤 Encodage des relations...")
    le = LabelEncoder()
    enc_labels = le.fit_transform(labels)
    num_labels = len(le.classes_)
    print(f"   ✓ {num_labels} classes : {list(le.classes_)}")

    # ── Split 80/10/10 stratifié ──────────────────────────────────────────────
    print("\n📊 Split train/val/test (stratifié, seed=42)...")
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        texts, enc_labels,
        test_size=CONFIG['VAL_SIZE'] + CONFIG['TEST_SIZE'],
        random_state=CONFIG['SEED'], stratify=enc_labels)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp,
        test_size=CONFIG['TEST_SIZE'] / (CONFIG['VAL_SIZE'] + CONFIG['TEST_SIZE']),
        random_state=CONFIG['SEED'], stratify=y_tmp)
    print(f"   ✓ Train={len(X_tr):,}  Val={len(X_val):,}  Test={len(X_te):,}")

    # ── Tokenizer & datasets ──────────────────────────────────────────────────
    print("\n🔧 Chargement tokenizer bert-base-uncased...")
    tokenizer = BertTokenizer.from_pretrained(CONFIG['MODEL_NAME'])

    train_ds = RSTDataset(X_tr,  y_tr,  tokenizer, CONFIG['MAX_LENGTH'])
    val_ds   = RSTDataset(X_val, y_val, tokenizer, CONFIG['MAX_LENGTH'])
    test_ds  = RSTDataset(X_te,  y_te,  tokenizer, CONFIG['MAX_LENGTH'])

    train_dl = DataLoader(train_ds, batch_size=CONFIG['BATCH_SIZE'], shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=CONFIG['BATCH_SIZE'])
    test_dl  = DataLoader(test_ds,  batch_size=CONFIG['BATCH_SIZE'])

    # ── Weighted loss ─────────────────────────────────────────────────────────
    print("\n⚖️  Calcul des poids de classes...")
    class_weights = compute_class_weights(y_tr, num_labels, CONFIG['DEVICE'])
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    # ── Modèle ────────────────────────────────────────────────────────────────
    print("\n🤖 Chargement bert-base-uncased...")
    id2label = {i: l for i, l in enumerate(le.classes_)}
    label2id = {l: i for i, l in enumerate(le.classes_)}
    model = BertForSequenceClassification.from_pretrained(
        CONFIG['MODEL_NAME'],
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id
    )
    model.to(CONFIG['DEVICE'])
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   ✓ Paramètres totaux : {total_params/1e6:.1f}M")

    # ── Optimizer & scheduler cosine ──────────────────────────────────────────
    optimizer = AdamW(model.parameters(),
                      lr=CONFIG['LEARNING_RATE'],
                      weight_decay=CONFIG['WEIGHT_DECAY'])
    steps_per_epoch = len(train_dl) // CONFIG['GRAD_ACCUM']
    total_steps     = steps_per_epoch * CONFIG['EPOCHS']
    warmup_steps    = int(total_steps * CONFIG['WARMUP_RATIO'])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    print(f"   ✓ Total steps={total_steps}  Warmup={warmup_steps}")

    # ── Entraînement ──────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  🚀 ENTRAÎNEMENT — early stopping sur Val F1-macro (patience=3)")
    print(f"{'='*70}\n")

    best_f1m     = 0.0
    patience_cnt = 0
    history      = []
    os.makedirs(CONFIG['OUTPUT_DIR'], exist_ok=True)

    for epoch in range(1, CONFIG['EPOCHS'] + 1):
        print(f"\n📅 Epoch {epoch}/{CONFIG['EPOCHS']}")
        print("-" * 70)

        tr_loss, tr_acc = train_epoch(
            model, train_dl, optimizer, scheduler,
            criterion, CONFIG['DEVICE'], CONFIG['GRAD_ACCUM'])
        print(f"   Train → Loss: {tr_loss:.4f} | Acc: {tr_acc:.4f}")

        _, _, val_loss, val_acc, val_f1w, val_f1m = evaluate(
            model, val_dl, criterion, CONFIG['DEVICE'])
        print(f"   Val   → Loss: {val_loss:.4f} | Acc: {val_acc:.4f} "
              f"| F1-W: {val_f1w:.4f} | F1-M: {val_f1m:.4f}")

        history.append({
            'epoch': epoch,
            'train_loss': tr_loss, 'train_acc': tr_acc,
            'val_loss': val_loss,  'val_acc': val_acc,
            'val_f1w': val_f1w,    'val_f1m': val_f1m
        })

        if val_f1m > best_f1m:
            best_f1m     = val_f1m
            patience_cnt = 0
            model.save_pretrained(CONFIG['OUTPUT_DIR'])
            tokenizer.save_pretrained(CONFIG['OUTPUT_DIR'])
            import pickle
            with open(os.path.join(CONFIG['OUTPUT_DIR'],
                                   'label_encoder.pkl'), 'wb') as f:
                pickle.dump(le, f)
            print(f"   ⭐ Meilleur modèle sauvegardé ! F1-M = {best_f1m:.4f}")
        else:
            patience_cnt += 1
            print(f"   ⏳ Pas d'amélioration ({patience_cnt}/{CONFIG['PATIENCE']})")
            if patience_cnt >= CONFIG['PATIENCE']:
                print(f"\n🛑 Early stopping à l'époque {epoch}")
                break

    # ── Évaluation finale ─────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  📊 ÉVALUATION FINALE SUR TEST SET")
    print(f"{'='*70}\n")

    model = BertForSequenceClassification.from_pretrained(CONFIG['OUTPUT_DIR'])
    model.to(CONFIG['DEVICE'])

    preds, trues, _, te_acc, te_f1w, te_f1m = evaluate(
        model, test_dl, criterion, CONFIG['DEVICE'])

    print(f"\n🎯 RÉSULTATS FINAUX :")
    print(f"   • Accuracy  : {te_acc:.4f}  ({te_acc*100:.2f}%)")
    print(f"   • F1-W      : {te_f1w:.4f}")
    print(f"   • F1-Macro  : {te_f1m:.4f}")

    report = classification_report(
        trues, preds, target_names=le.classes_, digits=4)
    print(f"\n📋 RAPPORT PAR RELATION :\n{report}")

    # ── Historique ────────────────────────────────────────────────────────────
    print("\n📈 Historique d'entraînement :")
    for h in history:
        mark = " ← best" if abs(h['val_f1m'] - best_f1m) < 1e-6 else ""
        print(f"  Epoch {h['epoch']}: train_loss={h['train_loss']:.4f} "
              f"val_acc={h['val_acc']:.4f} val_f1m={h['val_f1m']:.4f}{mark}")

    # ── Sauvegarde rapport ────────────────────────────────────────────────────
    report_path = os.path.join(CONFIG['OUTPUT_DIR'], 'evaluation_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("BERT-base — Conditions identiques à DeBERTa-v3\n")
        f.write("Corpus : gum_scidtb_cleaned.json (20,445 paires, 22 classes)\n")
        f.write("Seed   : 42\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Accuracy     : {te_acc:.4f}  ({te_acc*100:.2f}%)\n")
        f.write(f"F1-Weighted  : {te_f1w:.4f}\n")
        f.write(f"F1-Macro     : {te_f1m:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\nHistorique d'entraînement:\n")
        for h in history:
            f.write(f"  Epoch {h['epoch']}: train_loss={h['train_loss']:.4f} "
                    f"val_acc={h['val_acc']:.4f} val_f1m={h['val_f1m']:.4f}\n")

    print(f"\n✅ Rapport : {report_path}")

    print(f"\n{'='*70}")
    print(f"  🎉 TERMINÉ — Meilleur F1-Macro val : {best_f1m:.4f}")
    print(f"{'='*70}")

    print(f"\n📊 COMPARAISON BERT → DeBERTa (à mettre à jour après ce run) :")
    print(f"   BERT-base  : Accuracy={te_acc*100:.2f}%  F1-M={te_f1m:.4f}")
    print(f"   DeBERTa-v3 : Accuracy=69.68%             F1-M=0.6505")
    print(f"   Δ Accuracy : {(te_acc-0.6968)*100:+.2f} pp")
    print(f"   Δ F1-Macro : {te_f1m-0.6505:+.4f}")


if __name__ == "__main__":
    main()
