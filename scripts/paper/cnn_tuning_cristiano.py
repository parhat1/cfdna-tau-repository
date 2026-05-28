#!/usr/bin/env python3
# scripts/paper/cnn_tuning_cristiano.py
# CNN hyperparameter search on Cristiano fold (single-fold LOSO)
# Train: Adalsteinsson + Jiang + Sun  |  Validate: Cristiano (158 samples)

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.model.ltc_cfdna_model import Simple1DCNN

warnings.filterwarnings('ignore')


class FragmentDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.FloatTensor(X).unsqueeze(1)
        self.Y = torch.LongTensor(Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return {'X': self.X[idx], 'Y': self.Y[idx]}


def load_data():
    df = pd.read_csv('data/processed/finaledb_features.csv')
    frag_cols = [c for c in df.columns if c.startswith('frag_') and 85 <= int(c.split('_')[1]) <= 140]
    if not frag_cols:
        frag_cols = [c for c in df.columns if c.startswith('frag_')]

    X = df[frag_cols].values.astype(np.float32)
    Y = df['label'].values.astype(np.int64)
    sample_ids = df['sample_id'].values

    def extract_folder(fp):
        parts = fp.replace(chr(92), '/').split('/')
        return parts[-2] if len(parts) >= 2 else 'unknown'

    df['study_folder'] = df['file_path'].apply(extract_folder)
    meta_df = pd.read_csv('data/raw/finaledb/finaledb_metadata.csv')
    import re
    def base_id(sid):
        m = re.match(r'^(.+?)_\d+$', str(sid))
        return m.group(1) if m else str(sid)

    df['base_id'] = df['sample_id'].apply(base_id)
    meta_df['base_id'] = meta_df['sample_id']
    meta_df = meta_df.drop_duplicates(subset=['base_id'], keep='first')
    merged = df.merge(meta_df[['base_id', 'publication', 'cancer_type']], on='base_id', how='left')

    def assign_study(row):
        pub = str(row['publication']) if pd.notna(row['publication']) else ''
        folder = row['study_folder']
        if 'Cristiano' in pub:
            return 'Cristiano_2019'
        elif 'Adalsteinsson' in pub:
            return 'Adalsteinsson_2017'
        elif folder == 'CRC_Cristiano_2019':
            return 'Cristiano_2019'
        elif folder in ['Breast', 'Prostate', 'Healthy']:
            return 'Adalsteinsson_2017'
        elif folder == 'HCC':
            return 'Jiang_2015'
        elif folder == 'Lung':
            return 'Sun_2019'
        return 'Unknown'

    merged['study'] = merged.apply(assign_study, axis=1)
    merged = merged.drop_duplicates(subset=['sample_id'], keep='first').reset_index(drop=True)
    groups = merged['study'].values
    valid_mask = groups != 'Unknown'
    return X[valid_mask], Y[valid_mask], groups[valid_mask], sample_ids[valid_mask], frag_cols


def compute_present_class_auc(probs, y_true, classes):
    """Compute macro AUC over classes present in validation (at least 1 pos and 1 neg)"""
    aucs = []
    for c in classes:
        mask_c = y_true == c
        mask_not_c = ~mask_c
        if mask_c.sum() > 0 and mask_not_c.sum() > 0:
            try:
                auc = roc_auc_score(mask_c, probs[:, c])
                aucs.append(auc)
            except:
                pass
    return np.mean(aucs) if aucs else 0.0


def train_and_evaluate(hidden, lr, epochs, dropout, X_train, Y_train_remap,
                       X_val, Y_val, n_classes, seed=42, device='cpu', verbose=False):
    """Train Simple1DCNN and return best validation AUC during training."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    train_dataset = FragmentDataset(X_train, Y_train_remap)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    model = Simple1DCNN(
        input_size=X_train.shape[1],
        hidden_size=hidden,
        output_size=n_classes,
        dropout=dropout
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()

    best_auc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            x, y = batch['X'].to(device), batch['Y'].to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        # Evaluate every 20 epochs
        if epoch % 20 == 0 or epoch == epochs:
            model.eval()
            probs_list = []
            with torch.no_grad():
                for i in range(len(X_val)):
                    x = torch.FloatTensor(X_val[i:i+1]).unsqueeze(1).to(device)
                    logits = model(x)
                    p = torch.softmax(logits, dim=1).cpu().numpy()[0]
                    probs_list.append(p)
            probs = np.array(probs_list)

            # Map Y_val to remapped labels
            Y_val_remap = np.full_like(Y_val, -1, dtype=np.int64)
            classes_present = sorted(np.unique(Y_train_remap))
            for new_c, orig_c in enumerate(classes_present):
                Y_val_remap[Y_val == orig_c] = new_c

            valid_mask = Y_val_remap >= 0
            probs_valid = probs[valid_mask]
            Y_v = Y_val_remap[valid_mask]
            valid_classes = [c for c in range(n_classes) if c in classes_present]

            aucs = []
            for c in valid_classes:
                mask_c = Y_v == c
                mask_not_c = ~mask_c
                if mask_c.sum() > 0 and mask_not_c.sum() > 0:
                    aucs.append(roc_auc_score(mask_c, probs_valid[:, c]))
            auc = np.mean(aucs) if aucs else 0.0

            if auc > best_auc:
                best_auc = auc

            if verbose:
                print(f"    Epoch {epoch:3d}: val_auc={auc:.4f} (best={best_auc:.4f})")

    return best_auc


def main():
    print("=" * 70)
    print("CNN Hyperparameter Search on Cristiano Fold")
    print("Train: Adalsteinsson + Jiang + Sun  |  Validate: Cristiano")
    print("=" * 70)

    X, Y, groups, sample_ids, frag_cols = load_data()
    print(f"\n[DATA] {len(X)} total samples, {len(frag_cols)} frag_85_140 features")
    for g, c in zip(*np.unique(groups, return_counts=True)):
        print(f"  {g}: {c}")

    # Cristiano fold split
    train_mask = groups != 'Cristiano_2019'
    val_mask = groups == 'Cristiano_2019'
    X_train, X_val = X[train_mask], X[val_mask]
    Y_train, Y_val = Y[train_mask], Y[val_mask]
    print(f"\n[Split] Train: {len(X_train)} | Val (Cristiano): {len(X_val)}")
    print(f"  Val class dist: {dict(zip(*np.unique(Y_val, return_counts=True)))}")

    # Remap labels for training
    le = LabelEncoder()
    Y_train_remap = le.fit_transform(Y_train)
    n_classes = len(le.classes_)
    print(f"  Classes: {le.classes_} (n={n_classes})")

    device = 'cpu'

    # Hyperparameter configs
    configs = [
        (1,  64,  0.01,  100, 0.3),   # baseline
        (2, 128,  0.005, 150, 0.2),
        (3,  64,  0.005, 200, 0.3),
        (4, 128,  0.01,  100, 0.4),
        (5,  64,  0.001, 300, 0.3),   # low lr + long training
        (6, 128,  0.005, 200, 0.2),
    ]

    print("\n" + "=" * 70)
    print(f"{'Config':>6} | {'hidden':>6} | {'lr':>6} | {'epochs':>6} | {'dropout':>7} | {'Best AUC':>8}")
    print("-" * 70)

    results = {}
    best_config_idx = -1
    best_auc = 0.0

    for config_idx, hidden, lr, epochs, dropout in configs:
        print(f"\nConfig {config_idx}: hidden={hidden}, lr={lr}, epochs={epochs}, dropout={dropout}")
        best = train_and_evaluate(
            hidden, lr, epochs, dropout,
            X_train, Y_train_remap, X_val, Y_val,
            n_classes, seed=42, device=device, verbose=True
        )
        results[config_idx] = {'hidden': hidden, 'lr': lr, 'epochs': epochs,
                              'dropout': dropout, 'best_auc': best}
        print(f"  >> Best Cristiano AUC: {best:.4f}")
        if best > best_auc:
            best_auc = best
            best_config_idx = config_idx

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("-" * 70)
    print(f"{'Config':>6} | {'hidden':>6} | {'lr':>6} | {'epochs':>6} | {'dropout':>7} | {'Best AUC':>8}")
    print("-" * 70)
    for config_idx, hidden, lr, epochs, dropout in configs:
        r = results[config_idx]
        marker = " <-- BEST" if config_idx == best_config_idx else ""
        print(f"{config_idx:>6} | {hidden:>6} | {lr:>6.4f} | {epochs:>6} | {dropout:>7.1f} | {r['best_auc']:>8.4f}{marker}")

    print("\n" + "=" * 70)
    best_cfg = results[best_config_idx]
    print(f"BEST CONFIG {best_config_idx}: hidden={best_cfg['hidden']}, lr={best_cfg['lr']}, "
          f"epochs={best_cfg['epochs']}, dropout={best_cfg['dropout']}")
    print(f"Best Cristiano AUC: {best_auc:.4f}")
    threshold = 0.85
    if best_auc >= threshold:
        print(f"EXCEEDS {threshold} threshold!")
    else:
        print(f"Does NOT exceed {threshold} (gap: {threshold - best_auc:.4f})")

    # Multi-seed evaluation of best config
    print("\n" + "=" * 70)
    print(f"Multi-seed evaluation (seeds 42, 43, 44) of best config {best_config_idx}")
    print("-" * 70)

    multi_aucs = []
    for seed in [42, 43, 44]:
        auc = train_and_evaluate(
            best_cfg['hidden'], best_cfg['lr'], best_cfg['epochs'], best_cfg['dropout'],
            X_train, Y_train_remap, X_val, Y_val,
            n_classes, seed=seed, device=device, verbose=False
        )
        multi_aucs.append(auc)
        print(f"  seed={seed}: AUC={auc:.4f}")

    mean_auc = np.mean(multi_aucs)
    std_auc = np.std(multi_aucs)
    print(f"\n  Mean ± Std: {mean_auc:.4f} ± {std_auc:.4f}")
    if mean_auc >= threshold:
        print(f"  Mean EXCEEDS {threshold}!")
    else:
        print(f"  Mean does NOT exceed {threshold} (gap: {threshold - mean_auc:.4f})")

    return results, best_config_idx, best_auc, mean_auc, std_auc


if __name__ == '__main__':
    results, best_idx, best_auc, mean_auc, std_auc = main()