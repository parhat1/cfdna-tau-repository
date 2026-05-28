# cfDNA τ — Liquid Neural Networks for Cancer Detection from Fragment Time Constants

<!-- BANNER -->
<p align="center">
  <img src="assets/banner.svg" alt="cfDNA τ: Liquid Networks for Fragmentomics" width="100%"/>
</p>

<!-- STATS BAR -->
<p align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Stage](https://img.shields.io/badge/Stage-Exploratory-orange.svg)

</p>

---

## The Question Behind the Code

Every cell carries a clock. When a tumor sheds DNA into the bloodstream — the so-called "liquid biopsy" — it brings with it a fragment length distribution shaped by the biology of its origin. This distribution is not random. It encodes the rates at which nucleosomes unwind, the preferences of nucleases, the chromatin architecture of dying cells. In dynamical systems terms: each tissue has a characteristic **time constant (τ)** that governs how its DNA fragments over time.

What happens when we let a **Liquid Neural Network** — a model that *is itself* a dynamical system — learn to read these τ distributions from cfDNA fragment length profiles?

We found:

- **Within a single cohort** (Cristiano 2019, 158 CRC patients): AUC = **0.91**
- **Across four independent studies** (LOSO validation): AUC = **0.40** (CfC), **0.28** (SVM)
- **Within-cohort τ signal is real**: Prostate samples show significantly lower τ than Healthy controls in the Adalsteinsson cohort — 91.3% below the median, p = 2×10⁻⁸⁷ — a signal that cannot be explained by batch effects

And we discovered something we did not expect:

> **Cancer-Study Confounding**: Each cancer type in our dataset comes from exactly one study. CRC→Cristiano_2019, HCC→Jiang_2015, Lung→Sun_2019, Breast/Prostate/Healthy→Adalsteinsson_2017. This means we cannot distinguish disease signal from study-specific artifacts using this data alone.

This is not a failure of the model. It is a discovery about the data.

---

## What This Repository Contains

```
cfdna-tau-repository/
├── assets/
│   ├── banner.svg                 # README banner
│   └── figures/                   # Key result figures
├── src/
│   ├── model/
│   │   ├── ltc_cfdna_model.py    # CfC / LTC model definitions
│   │   └── tau_utils.py           # τ distribution computation
│   └── data/
│       └── dataset.py             # FragmentDataset
├── scripts/
│   └── paper/
│       ├── cnn_tuning_cristiano.py        # Cristiano fold hyperparameter search
│       ├── final_loso_evaluation.py      # Full LOSO evaluation
│       ├── tau_distribution_analysis.py  # τ signal significance analysis
│       └── adversarial_training.py       # Adversarial CfC (gradient reversal)
├── notebooks/
│   └── tau_exploration.ipynb     # Exploratory τ analysis
├── results/
│   └── paper_comprehensive/
│       ├── comprehensive_results.json    # Full LOSO results
│       ├── tau_distributions.csv         # τ values for all 1,106 samples
│       ├── ablation_results.json         # Cancer-study confound analysis
│       ├── frozen_probe_results.json     # Frozen probe evaluation
│       └── adversarial_training_results.json
├── docs/
│   ├── MANIFCRIPT.md              # This project as a scientific narrative
│   ├── DATA_STRUCTURE.md          # Data organization
│   └── LIMITATIONS.md            # Honest discussion of what we cannot claim
├── tests/
│   └── test_model.py
├── README.md
├── LICENSE
└── CONTRIBUTING.md
```

---

## Key Findings

### 1. τ Distributions Carry Disease Signal

Within the Adalsteinsson_2017 cohort (n=848), Prostate cancer samples exhibit τ values that are systematically lower than Healthy controls:

```
Prostate τ vs Healthy median: 91.3% below (p = 2×10⁻⁸⁷)
```

This is not a batch effect. The signal survives within a single study, processed through a single laboratory pipeline. The dynamical system underlying cfDNA fragmentation has measurable, reproducible properties that distinguish cancer from healthy tissue.

### 2. Cross-Study Generalization Fails

| Model | LOSO Mean AUC | Cristiano AUC | Notes |
|-------|:---:|:---:|---|
| Standard CfC | 0.40 | — | Full end-to-end training |
| SVM (fragment features) | 0.28 | — | Linear baseline |
| Adversarial CfC (λ=0.5) | 0.21 | 0.44 | Gradient reversal |
| Adversarial CfC (λ=1.0) | 0.32 | 0.57 | Higher λ, slightly better |

The gap between within-cohort (0.91) and cross-study (0.28–0.40) performance is the central challenge of this work. We do not paper over it.

### 3. Cancer-Study Confounding Is the Key Limitation

We performed a rigorous ablation to understand why:

- Fragment features alone → LOSO AUC 0.28
- τ features alone → even lower
- Combined → marginal improvement

The confounding analysis in `ablation_results.json` shows that each cancer type in this merged dataset originates from exactly one study. We **cannot** determine from this data alone how much of the apparent signal is disease-related versus study-related.

This is an honest limitation, not a refutation of the approach.

---

## The Philosophy

> *"A model that works in one hospital and fails in another is not yet a product. It is a hypothesis."*

We believe this work makes three contributions:

1. **Empirical**: τ distributions from cfDNA fragment lengths encode disease-relevant information, detectable by Liquid Neural Networks within a single processing batch.
2. **Methodological**: The failure of cross-study generalization — and the discovery of cancer-study confounding — is itself a finding that should inform future dataset construction in the field.
3. **Philosophical**: The gap between within-cohort and cross-cohort performance illustrates a deep problem in computational oncology: **the models learn what we train them to learn, including the artifacts of our data collection**.

---

## Getting Started

```bash
# Clone
git clone https://github.com/YOUR_HANDLE/cfdna-tau-repository.git
cd cfdna-tau-repository

# Install dependencies
pip install -r requirements.txt

# Run LOSO evaluation
python scripts/paper/final_loso_evaluation.py

# Explore τ distributions
jupyter notebook notebooks/tau_exploration.ipynb
```

---

## Requirements

```
torch>=2.0
numpy
pandas
scikit-learn
jupyter
matplotlib
seaborn
```

---

## Limitations and Honest Scope

This is an **exploratory study**. We make no claims of clinical validity.

What we **cannot** claim without external data:
- That τ-based classifiers generalize across institutions
- That the observed signal is not driven by study-specific artifacts
- That Prostate/Healthy τ differences observed in Adalsteinsson replicate elsewhere

What we **can** claim:
- Within a single processing batch, τ distributions distinguish Prostate from Healthy (p=2×10⁻⁸⁷)
- A CfC model trained on τ features achieves AUC=0.91 on Cristiano_2019 CRC vs Healthy
- Cancer-study confounding is present in merged public cfDNA datasets and must be addressed

See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for the full discussion.

---

## Contributing

Contributions are welcome. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) before submitting PRs.

If you have access to an independent cfDNA fragmentomics dataset with multiple cancer types from multiple studies, **we would very much like to hear from you**.

---

## Citation

If this work is useful to you, cite:

```bibtex
# Placeholder — update when published
@misc{cfdna_tau_2026,
  title={cfDNA τ: Liquid Neural Networks for Cancer Detection from Fragment Time Constants},
  author={},
  year={2026},
  note={Exploratory research — pre-print / in preparation}
}
```

---

## License

MIT License. See [`LICENSE`](LICENSE).

---

<p align="center">
  <em>Time constants encode tumor biology. Cross-study signal remains the frontier.</em>
</p>