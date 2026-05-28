#!/usr/bin/env python3
# scripts/paper/adversarial_training.py
# Publication-quality experiment: Standard CfC vs AdversarialCfC (gradient reversal)
# LOSO on 4 studies to measure cross-study generalization

import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.model.ltc_cfdna_model import cfDNALiquidNet, AdversarialCfC

warnings.filterwarnings('ignore')
torch.manual_seed(42)
np.random.seed(42)


class FragmentDataset(Dataset):
    def __init__(self, X, Y, study_labels=None):
        X = torch.FloatTensor(X).unsqueeze(1)
        self.X = X
        self.Y = torch.LongTensor(Y)
        self.study_labels = torch.LongTensor(study_labels) if study_labels is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.study_labels is not None:
            return {'X': self.X[idx], 'Y': self.Y[idx], 'study': self.study_labels[idx]}
        return {'X': self.X[idx], 'Y': self.Y[idx]}


def load_data():
    """Load data and assign study labels using the same logic as final_loso_evaluation.py"""
    df = pd.read_csv('data/processed/finaledb_features.csv')

    # Use frag_85_140 features (56 features, matching standard experiment setup)
    frag_cols = [c for c in df.columns if c.startswith('frag_') and 85 <= int(c.split('_')[1]) <= 140]
    if not frag_cols:
        frag_cols = [c for c in df.columns if c.startswith('frag_')]

    X = df[frag_cols].values.astype(np.float32)
    Y = df['label'].values.astype(np.int64)

    # Extract study from file_path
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
        if 'Cristiano' in pub: return 'Cristiano_2019'
        elif 'Adalsteinsson' in pub: return 'Adalsteinsson_2017'
        elif folder == 'CRC_Cristiano_2019': return 'Cristiano_2019'
        elif folder in ['Breast', 'Prostate', 'Healthy']: return 'Adalsteinsson_2017'
        elif folder == 'HCC': return 'Jiang_2015'
        elif folder == 'Lung': return 'Sun_2019'
        return 'Unknown'

    merged['study'] = merged.apply(assign_study, axis=1)
    merged = merged.drop_duplicates(subset=['sample_id'], keep='first').reset_index(drop=True)
    groups = merged['study'].values
    valid_mask = groups != 'Unknown'

    return X[valid_mask], Y[valid_mask], groups[valid_mask], frag_cols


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


def train_standard_cfc(X_train, Y_train_remap, input_size, hidden_size=64, n_classes=6,
                       epochs=60, lr=0.02, batch_size=32, device='cpu', seed=42):
    """Train standard CfC baseline — deterministic seed, full epoch run"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    train_dataset = FragmentDataset(X_train, Y_train_remap)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = cfDNALiquidNet(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=n_classes,
        model_type='cfc',
        dropout=0.3
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            x, y = batch['X'].to(device), batch['Y'].to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

    return model


def train_adversarial_cfc(X_train, Y_train_remap, study_train, input_size, hidden_size=64,
                          n_classes=6, n_studies=4, epochs=60, lr=0.02, batch_size=32,
                          device='cpu', seed=42, lambda_=0.5):
    """Train AdversarialCfC with gradient reversal"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    train_dataset = FragmentDataset(X_train, Y_train_remap, study_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = AdversarialCfC(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=n_classes,
        n_studies=n_studies,
        dropout=0.3,
        adv_lambda=lambda_
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            x, y_disease, y_study = batch['X'].to(device), batch['Y'].to(device), batch['study'].to(device)
            optimizer.zero_grad()

            disease_logits, study_logits = model(x)

            disease_loss = criterion(disease_logits, y_disease)
            study_loss = criterion(study_logits, y_study)

            # Gradient reversal: total_loss = disease_loss - lambda * study_loss
            # This makes feature extractor minimize study_loss (fool study classifier)
            total_loss = disease_loss - lambda_ * study_loss

            total_loss.backward()
            optimizer.step()

    return model


def evaluate_model(model, X_val, Y_val, le_disease, device='cpu'):
    """Evaluate disease classifier, return per-class AUC"""
    model.eval()

    n_classes = len(le_disease.classes_)

    # Disease classifier AUC
    disease_probs = []
    with torch.no_grad():
        for i in range(len(X_val)):
            x = torch.FloatTensor(X_val[i:i+1]).unsqueeze(1).to(device)
            disease_logits, _ = model(x)
            p = torch.softmax(disease_logits, dim=1).cpu().numpy()[0]
            disease_probs.append(p)
    disease_probs = np.array(disease_probs)

    # Map Y_val to new indices using le_disease
    Y_val_remap = np.full_like(Y_val, -1, dtype=np.int64)
    for new_c, orig_c in enumerate(le_disease.classes_):
        Y_val_remap[Y_val == orig_c] = new_c

    valid_mask = Y_val_remap >= 0
    probs_valid = disease_probs[valid_mask]
    Y_v = Y_val_remap[valid_mask]

    aucs = []
    for c in range(n_classes):
        mask_c = Y_v == c
        mask_not_c = ~mask_c
        if mask_c.sum() > 0 and mask_not_c.sum() > 0:
            try:
                auc = roc_auc_score(mask_c, probs_valid[:, c])
                aucs.append(auc)
            except:
                pass
    disease_auc = np.mean(aucs) if aucs else 0.0

    return disease_auc, disease_probs


def run_loso_standard_cfc(X, Y, groups, frag_cols, seed=42, device='cpu'):
    """Run LOSO with standard CfC"""
    loo = LeaveOneGroupOut()
    unique_studies = sorted(set(groups))
    fold_results = {}

    for fold_idx, (train_idx, val_idx) in enumerate(loo.split(X, Y, groups=groups)):
        val_study = unique_studies[fold_idx]

        X_train, X_val = X[train_idx], X[val_idx]
        Y_train, Y_val = Y[train_idx], Y[val_idx]

        le = LabelEncoder()
        Y_train_remap = le.fit_transform(Y_train)
        n_classes = len(le.classes_)

        model = train_standard_cfc(
            X_train, Y_train_remap, input_size=len(frag_cols),
            hidden_size=64, n_classes=n_classes,
            epochs=60, lr=0.02, batch_size=32,
            device=device, seed=seed
        )

        # Evaluate
        model.eval()
        probs_list = []
        with torch.no_grad():
            for i in range(len(X_val)):
                x = torch.FloatTensor(X_val[i:i+1]).unsqueeze(1).to(device)
                logits = model(x)
                p = torch.softmax(logits, dim=1).cpu().numpy()[0]
                probs_list.append(p)
        probs = np.array(probs_list)

        # Map validation labels
        Y_val_remap = np.full_like(Y_val, -1, dtype=np.int64)
        for new_c, orig_c in enumerate(le.classes_):
            Y_val_remap[Y_val == orig_c] = new_c

        valid_mask = Y_val_remap >= 0
        probs_valid = probs[valid_mask]
        Y_v = Y_val_remap[valid_mask]

        aucs = []
        for c in range(n_classes):
            mask_c = Y_v == c
            mask_not_c = ~mask_c
            if mask_c.sum() > 0 and mask_not_c.sum() > 0:
                aucs.append(roc_auc_score(mask_c, probs_valid[:, c]))
        auc = np.mean(aucs) if aucs else 0.0

        fold_results[val_study] = {
            'auc': float(auc),
            'n_samples': int(len(val_idx)),
            'n_train_samples': int(len(train_idx))
        }

    return fold_results


def run_loso_adversarial_cfc(X, Y, groups, frag_cols, lambda_=0.5, seed=42, device='cpu'):
    """Run LOSO with AdversarialCfC"""
    loo = LeaveOneGroupOut()
    unique_studies = sorted(set(groups))
    fold_results = {}

    for fold_idx, (train_idx, val_idx) in enumerate(loo.split(X, Y, groups=groups)):
        val_study = unique_studies[fold_idx]

        X_train, X_val = X[train_idx], X[val_idx]
        Y_train, Y_val = Y[train_idx], Y[val_idx]
        groups_train = groups[train_idx]

        le_disease = LabelEncoder()
        Y_train_remap = le_disease.fit_transform(Y_train)
        n_classes = len(le_disease.classes_)

        le_study = LabelEncoder()
        study_train_encoded = le_study.fit_transform(groups_train)
        n_studies = len(le_study.classes_)

        model = train_adversarial_cfc(
            X_train, Y_train_remap, study_train_encoded,
            input_size=len(frag_cols), hidden_size=64,
            n_classes=n_classes, n_studies=n_studies,
            epochs=60, lr=0.02, batch_size=32,
            device=device, seed=seed, lambda_=lambda_
        )

        # Evaluate disease classifier
        disease_auc, disease_probs = evaluate_model(model, X_val, Y_val, le_disease, device)

        # Evaluate study classifier accuracy on TRAINING set
        # (adversarial should make this near random = 1/n_studies)
        model.eval()
        study_preds = []
        study_true = []
        with torch.no_grad():
            for i in range(len(X_train)):
                x = torch.FloatTensor(X_train[i:i+1]).unsqueeze(1).to(device)
                _, study_logits = model(x)
                pred = study_logits.argmax(dim=1).cpu().item()
                study_preds.append(pred)
                study_true.append(study_train_encoded[i])
        study_acc = np.mean(np.array(study_preds) == np.array(study_true))

        fold_results[val_study] = {
            'auc': float(disease_auc),
            'study_acc': float(study_acc),
            'n_samples': int(len(val_idx)),
            'n_train_samples': int(len(train_idx)),
            'lambda': float(lambda_)
        }

    return fold_results


def main():
    print("=" * 70)
    print("Adversarial Training Experiment: Standard CfC vs AdversarialCfC")
    print("=" * 70)

    # Load data
    X, Y, groups, frag_cols = load_data()
    print(f"\n[DATA] {len(X)} samples, {len(frag_cols)} fragment features (frag_85_140)")
    studies, counts = np.unique(groups, return_counts=True)
    for s, c in zip(studies, counts):
        print(f"  {s}: {c} samples")
    print()

    device = 'cpu'
    seed = 42

    results = {}

    # Run 1: Standard CfC (baseline)
    print("\n" + "-" * 70)
    print("Running Standard CfC (baseline)...")
    print("-" * 70)
    standard_results = run_loso_standard_cfc(X, Y, groups, frag_cols, seed=seed, device=device)
    results['standard_cfc'] = standard_results
    for study, r in standard_results.items():
        print(f"  {study}: AUC = {r['auc']:.4f}")

    # Run 2: AdversarialCfC with lambda=0.5
    print("\n" + "-" * 70)
    print("Running AdversarialCfC (lambda=0.5)...")
    print("-" * 70)
    adv_05_results = run_loso_adversarial_cfc(X, Y, groups, frag_cols, lambda_=0.5, seed=seed, device=device)
    results['adversarial_cfc_lambda_0.5'] = adv_05_results
    for study, r in adv_05_results.items():
        print(f"  {study}: Disease AUC = {r['auc']:.4f}, Study classifier acc = {r['study_acc']:.4f}")

    # Run 3: AdversarialCfC with lambda=1.0
    print("\n" + "-" * 70)
    print("Running AdversarialCfC (lambda=1.0)...")
    print("-" * 70)
    adv_10_results = run_loso_adversarial_cfc(X, Y, groups, frag_cols, lambda_=1.0, seed=seed, device=device)
    results['adversarial_cfc_lambda_1.0'] = adv_10_results
    for study, r in adv_10_results.items():
        print(f"  {study}: Disease AUC = {r['auc']:.4f}, Study classifier acc = {r['study_acc']:.4f}")

    # Compute overall statistics
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    all_aucs = {
        'Standard CfC': [r['auc'] for r in standard_results.values()],
        'AdvCfC (λ=0.5)': [r['auc'] for r in adv_05_results.values()],
        'AdvCfC (λ=1.0)': [r['auc'] for r in adv_10_results.values()],
    }

    print(f"\n{'Model':<22} {'Mean AUC':<12} {'Std':<10} {'Cristiano AUC':<16}")
    print("-" * 60)

    for name, aucs in all_aucs.items():
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)
        # Cristiano AUC
        if 'Standard' in name:
            c_val = standard_results.get('Cristiano_2019', {}).get('auc', 0)
        elif '0.5' in name:
            c_val = adv_05_results.get('Cristiano_2019', {}).get('auc', 0)
        else:
            c_val = adv_10_results.get('Cristiano_2019', {}).get('auc', 0)
        print(f"{name:<22} {mean_auc:.4f}       {std_auc:.4f}    {c_val:.4f}")

    print("\n" + "-" * 60)
    print("Study classifier accuracy (should be ~1/n_studies if adversarial working):")
    print("-" * 60)
    random_baseline = 1.0 / 4.0
    print(f"Random baseline: {random_baseline:.4f}")
    for name, res in [('AdvCfC (λ=0.5)', adv_05_results), ('AdvCfC (λ=1.0)', adv_10_results)]:
        study_accs = [r['study_acc'] for r in res.values()]
        print(f"  {name}: mean study acc = {np.mean(study_accs):.4f}")

    # Save results
    output_dir = Path('results/paper_comprehensive')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'adversarial_training_results.json'

    # Convert to JSON-serializable format
    save_data = {
        'experiment': 'adversarial_training_loso',
        'seed': seed,
        'epochs': 60,
        'lr': 0.02,
        'batch_size': 32,
        'models': {
            'standard_cfc': {
                'description': 'Standard CfC baseline, end-to-end trained',
                'fold_results': standard_results,
                'overall_mean_auc': float(np.mean([r['auc'] for r in standard_results.values()])),
                'overall_std_auc': float(np.std([r['auc'] for r in standard_results.values()])),
            },
            'adversarial_cfc_lambda_0.5': {
                'description': 'AdversarialCfC with lambda=0.5',
                'fold_results': adv_05_results,
                'overall_mean_auc': float(np.mean([r['auc'] for r in adv_05_results.values()])),
                'overall_std_auc': float(np.std([r['auc'] for r in adv_05_results.values()])),
                'mean_study_acc': float(np.mean([r['study_acc'] for r in adv_05_results.values()])),
            },
            'adversarial_cfc_lambda_1.0': {
                'description': 'AdversarialCfC with lambda=1.0',
                'fold_results': adv_10_results,
                'overall_mean_auc': float(np.mean([r['auc'] for r in adv_10_results.values()])),
                'overall_std_auc': float(np.std([r['auc'] for r in adv_10_results.values()])),
                'mean_study_acc': float(np.mean([r['study_acc'] for r in adv_10_results.values()])),
            },
        },
        'random_study_baseline': random_baseline,
    }

    with open(output_path, 'w') as f:
        json.dump(save_data, f, indent=2)

    print(f"\n[DONE] Results saved to: {output_path}")
    return save_data


if __name__ == '__main__':
    main()