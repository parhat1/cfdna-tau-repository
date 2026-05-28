#!/usr/bin/env python3
# scripts/paper/final_loso_evaluation.py
# 论文用：干净、可复现的LOSO评估（多seed平均）
# 对比：SVM(frag) vs CfC vs LR(hidden states) vs SVM(frag+τ)

import sys
import json
import warnings
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import roc_auc_score
from scipy.stats import kruskal
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.model.ltc_cfdna_model import cfDNALiquidNet

warnings.filterwarnings('ignore')
torch.manual_seed(42)
np.random.seed(42)


class FragmentDataset(Dataset):
    def __init__(self, X, Y):
        X = torch.FloatTensor(X).unsqueeze(1)
        self.X = X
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
    return X[valid_mask], Y[valid_mask], groups[valid_mask], sample_ids[valid_mask], frag_cols


def extract_hidden_states(model, X, device='cpu'):
    model.eval()
    hidden_states = []
    with torch.no_grad():
        for i in range(len(X)):
            x = torch.FloatTensor(X[i:i+1]).unsqueeze(1).to(device)
            x = model.input_proj(x)
            x = x.transpose(1, 2)
            h, final_h = model.rnn(x)
            hidden_states.append(final_h.squeeze().cpu().numpy())
    return np.array(hidden_states, dtype=np.float32)


def extract_tau_distribution(model, X, device='cpu'):
    model.eval()
    tau_values = model.get_time_constants()
    n_neurons = len(tau_values)
    tau_33 = np.sort(tau_values)[int(n_neurons * 0.33)]
    tau_67 = np.sort(tau_values)[int(n_neurons * 0.67)]

    tau_distributions = []
    with torch.no_grad():
        for i in range(len(X)):
            x = torch.FloatTensor(X[i:i+1]).unsqueeze(1).to(device)
            x = model.input_proj(x)
            x = x.transpose(1, 2)
            h, final_h = model.rnn(x)
            final_h_flat = final_h.squeeze().cpu().numpy()
            activations = np.abs(final_h_flat)
            fast_mask = tau_values < tau_33
            slow_mask = tau_values > tau_67
            fast_ratio = activations[fast_mask].sum() / (activations.sum() + 1e-10)
            slow_ratio = activations[slow_mask].sum() / (activations.sum() + 1e-10)
            tau_distributions.append({
                'tau_fast_ratio': float(fast_ratio),
                'tau_slow_ratio': float(slow_ratio),
                'weighted_tau': float(np.average(tau_values, weights=activations)),
                'tau_median': float(np.median(tau_values)),
                'tau_std': float(np.std(tau_values)),
            })
    return tau_distributions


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


def train_cfc_model(X_train, Y_train_remap, input_size, hidden_size=64, n_classes=6,
                    epochs=80, lr=0.02, batch_size=32, device='cpu', seed=42):
    """Train CfC — deterministic seed, full epoch run, NO early stopping selection"""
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


def run_loso_fold(method, X, Y, groups, frag_cols, seed=42, device='cpu'):
    """
    Run one LOSO fold for one seed.
    Returns dict with per-study AUCs for this seed.
    method: 'svm' | 'cfcdirect' | 'lr_hs' | 'svm_tau'
    """
    loo = LeaveOneGroupOut()
    unique_studies = sorted(set(groups))
    fold_aucs = {study: [] for study in unique_studies}

    for fold_idx, (train_idx, val_idx) in enumerate(loo.split(X, Y, groups=groups)):
        val_study = unique_studies[fold_idx]
        X_train, X_val = X[train_idx], X[val_idx]
        Y_train, Y_val = Y[train_idx], Y[val_idx]

        if method == 'svm' or method == 'svm_tau':
            # Extract τ if needed
            if method == 'svm_tau':
                # Train a throwaway CfC just to get τ features (same random init each seed)
                le_cfc = LabelEncoder()
                Y_train_remap = le_cfc.fit_transform(Y_train)
                cfc_model = train_cfc_model(
                    X_train, Y_train_remap, input_size=len(frag_cols),
                    hidden_size=64, n_classes=len(le_cfc.classes_),
                    epochs=20, seed=seed, device=device
                )
                tau_dists_train = extract_tau_distribution(cfc_model, X_train, device)
                tau_dists_val = extract_tau_distribution(cfc_model, X_val, device)
                tau_cols = ['tau_fast_ratio', 'tau_slow_ratio', 'weighted_tau', 'tau_median', 'tau_std']
                tau_train = np.array([[d[c] for c in tau_cols] for d in tau_dists_train], dtype=np.float32)
                tau_val = np.array([[d[c] for c in tau_cols] for d in tau_dists_val], dtype=np.float32)
                X_train_aug = np.concatenate([X_train, tau_train], axis=1)
                X_val_aug = np.concatenate([X_val, tau_val], axis=1)
                pipeline = Pipeline([
                    ('scaler', StandardScaler()),
                    ('select', SelectKBest(mutual_info_classif, k=56)),
                    ('svm', SVC(C=0.07, gamma=0.014, kernel='rbf', probability=True, random_state=seed))
                ])
                pipeline.fit(X_train_aug, Y_train)
                probs = pipeline.predict_proba(X_val_aug)
                classes = pipeline.classes_
            else:
                pipeline = Pipeline([
                    ('scaler', StandardScaler()),
                    ('select', SelectKBest(mutual_info_classif, k=48)),
                    ('svm', SVC(C=0.07, gamma=0.014, kernel='rbf', probability=True, random_state=seed))
                ])
                pipeline.fit(X_train, Y_train)
                probs = pipeline.predict_proba(X_val)
                classes = pipeline.classes_

            auc = compute_present_class_auc(probs, Y_val, classes)
            fold_aucs[val_study].append(auc)

        elif method == 'cfcdirect':
            le = LabelEncoder()
            Y_train_remap = le.fit_transform(Y_train)
            n_classes = len(le.classes_)

            model = train_cfc_model(
                X_train, Y_train_remap, input_size=len(frag_cols),
                hidden_size=64, n_classes=n_classes,
                epochs=80, seed=seed, device=device
            )
            model.eval()

            probs_list = []
            with torch.no_grad():
                for i in range(len(X_val)):
                    x = torch.FloatTensor(X_val[i:i+1]).unsqueeze(1).to(device)
                    logits = model(x)
                    p = torch.softmax(logits, dim=1).cpu().numpy()[0]
                    probs_list.append(p)
            probs = np.array(probs_list)

            # Map Y_val to new indices
            Y_val_remap = np.full_like(Y_val, -1, dtype=np.int64)
            for new_c, orig_c in enumerate(le.classes_):
                Y_val_remap[Y_val == orig_c] = new_c

            # Only classes 0..n_classes-1 are valid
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
            fold_aucs[val_study].append(auc)

        elif method == 'lr_hs':
            le = LabelEncoder()
            Y_train_remap = le.fit_transform(Y_train)

            model = train_cfc_model(
                X_train, Y_train_remap, input_size=len(frag_cols),
                hidden_size=64, n_classes=len(le.classes_),
                epochs=80, seed=seed, device=device
            )
            model.eval()

            hs_train = extract_hidden_states(model, X_train, device)
            hs_val = extract_hidden_states(model, X_val, device)

            lr_model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
            lr_model.fit(hs_train, Y_train)
            probs = lr_model.predict_proba(hs_val)
            classes = lr_model.classes_

            auc = compute_present_class_auc(probs, Y_val, classes)
            fold_aucs[val_study].append(auc)

    # Average across 1 fold (LOSO has 4 folds)
    return {study: np.mean(aucs) for study, aucs in fold_aucs.items()}


def run_multi_seed(method, X, Y, groups, frag_cols, n_seeds=5, device='cpu'):
    """Run LOSO for n_seeds and return mean±std per study"""
    all_seed_results = []
    for seed in range(42, 42 + n_seeds):
        seed_result = run_loso_fold(method, X, Y, groups, frag_cols, seed=seed, device=device)
        all_seed_results.append(seed_result)

    unique_studies = sorted(set(groups))
    per_study = {}
    for study in unique_studies:
        vals = [r[study] for r in all_seed_results]
        per_study[study] = {
            'mean': float(np.mean(vals)),
            'std': float(np.std(vals)),
        }

    all_aucs = [v for r in all_seed_results for v in r.values()]
    overall = {
        'mean': float(np.mean(all_aucs)),
        'std': float(np.std(all_aucs)),
    }

    return {'per_study': per_study, 'overall': overall, 'seed_results': all_seed_results}


def main():
    print("=" * 60)
    print("论文用：干净可复现的LOSO评估（5 seed平均）")
    print("=" * 60)

    X, Y, groups, sample_ids, frag_cols = load_data()
    print(f"\n[DATA] {len(X)}样本, {len(frag_cols)}个frag特征")
    studies, counts = np.unique(groups, return_counts=True)
    for s, c in zip(studies, counts):
        print(f"  {s}: {c}")
    print()

    device = 'cpu'
    methods = ['svm', 'cfcdirect', 'lr_hs', 'svm_tau']
    method_names = {
        'svm': 'SVM(frag)',
        'cfcdirect': 'CfC(direct)',
        'lr_hs': 'LR(hs)',
        'svm_tau': 'SVM(frag+τ)',
    }

    all_results = {}
    for method in methods:
        print(f"Running {method_names[method]}...")
        result = run_multi_seed(method, X, Y, groups, frag_cols, n_seeds=5, device=device)
        all_results[method] = result

        # Print per-study
        for study in result['per_study']:
            m = result['per_study'][study]['mean']
            s = result['per_study'][study]['std']
            print(f"  {study[:30]}: {m:.4f} ± {s:.4f}")
        ov = result['overall']
        print(f"  Overall: {ov['mean']:.4f} ± {ov['std']:.4f}\n")

    # Summary table
    print("=" * 60)
    print("汇总表（5 seed平均）:")
    print("-" * 60)
    print(f"{'Method':<16} {'Overall AUC':<14} {'':3}", end='')
    studies = sorted(set(groups))
    for st in studies:
        print(f" {st[:12]:<12}", end='')
    print()
    print("-" * 60)
    for method in methods:
        ov = all_results[method]['overall']
        print(f"{method_names[method]:<16} {ov['mean']:.4f}±{ov['std']:.3f}  ", end='')
        for st in studies:
            m = all_results[method]['per_study'][st]['mean']
            s = all_results[method]['per_study'][st]['std']
            print(f" {m:.3f}±{s:.2f} ", end='')
        print()

    # τ生物学验证
    print("\n" + "=" * 60)
    print("τ生物学验证（Kruskal-Wallis H检验）:")
    print("-" * 60)

    le_cfc = LabelEncoder()
    Y_remap = le_cfc.fit_transform(Y)
    model = train_cfc_model(X, Y_remap, input_size=len(frag_cols),
                            hidden_size=64, n_classes=len(le_cfc.classes_),
                            epochs=20, seed=42, device=device)
    tau_dists = extract_tau_distribution(model, X, device)
    tau_cols = ['tau_fast_ratio', 'tau_slow_ratio', 'weighted_tau', 'tau_median', 'tau_std']
    tau_arr = np.array([[d[c] for c in tau_cols] for d in tau_dists], dtype=np.float32)

    for col_idx, col in enumerate(tau_cols):
        groups_by_cancer = [tau_arr[Y == c, col_idx] for c in sorted(np.unique(Y))]
        try:
            H, p = kruskal(*groups_by_cancer)
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'
        except ValueError:
            H, p = 0.0, 1.0
            sig = 'n.s. (constant)'
        print(f"  τ_{col[4:]}: H={H:.1f}, p={p:.2e} {sig}")

    # Save
    output_dir = Path('results/paper_comprehensive')
    output_dir.mkdir(parents=True, exist_ok=True)

    save_data = {}
    for method in methods:
        save_data[method] = {
            'method': method_names[method],
            'overall_mean': all_results[method]['overall']['mean'],
            'overall_std': all_results[method]['overall']['std'],
            'per_study': all_results[method]['per_study'],
        }

    with open(output_dir / 'final_loso_results.json', 'w') as f:
        json.dump(save_data, f, indent=2)

    print(f"\n[DONE] 保存至: {output_dir / 'final_loso_results.json'}")
    return save_data


if __name__ == '__main__':
    main()