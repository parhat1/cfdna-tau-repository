# cfDNA τ — Fragment Time Constants Encode Tumor Biology

<p align="center">
  <img src="assets/banner.svg" alt="cfDNA τ: Liquid Networks for Fragmentomics" width="100%"/>
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Stage](https://img.shields.io/badge/Stage-Exploratory-orange.svg)

</p>

---

## The Biological Question

When a tumor cell dies, it releases DNA fragments into the bloodstream. These fragments are not random — they carry the signature of how the cell died, what nucleases were active, and how open the chromatin was at the time of death.

This is the **fragment time constant (τ)**: a dynamical property that describes how cfDNA fragments over time in the blood. We asked whether τ values differ between cancer and healthy tissue — and whether a Liquid Neural Network (a model that learns dynamical systems) can detect these differences.

---

## Key Findings

### 1. τ Signal Is Real (Within a Single Cohort)

In the Adalsteinsson_2017 cohort (n=848), Prostate cancer samples had significantly lower τ values than Healthy controls:

```
91.3% of Prostate samples fell below the Healthy median
p = 2×10⁻⁸⁷
```

This signal cannot be a batch effect — all samples were processed in the same lab, same pipeline. The dynamical properties of cfDNA fragments genuinely differ between Prostate cancer and Healthy tissue.

### 2. Cancer Detection Works Within a Cohort

On the Cristiano_2019 colorectal cancer cohort (n=158, CRC vs Healthy):

```
CfC classifier AUC = 0.91
```

A Liquid Neural Network trained on τ-distribution features can distinguish CRC from Healthy within a single study with high accuracy.

### 3. Cross-Study Generalization Fails

In Leave-One-Study-Out (LOSO) validation across four independent studies:

| Model | Mean AUC | Notes |
|-------|:---:|---|
| Standard CfC | 0.40 | Trained end-to-end |
| SVM (fragments only) | 0.28 | Linear baseline |

The gap between within-cohort (0.91) and cross-study (0.28–0.40) performance is real. The models learn study-specific patterns, not disease-generalizable ones.

### 4. Cancer-Study Confounding Limits Interpretation

**Critical discovery**: In our merged dataset, each cancer type comes from exactly one study:

| Cancer | Source Study |
|--------|-------------|
| CRC | Cristiano_2019 |
| HCC | Jiang_2015 |
| Lung | Sun_2019 |
| Breast/Prostate/Healthy | Adalsteinsson_2017 |

This is a biological dataset problem, not a model problem. We cannot determine how much of the CRC-AUC=0.91 reflects tumor biology versus Cristiano-specific artifacts.

---

## What τ Means Biologically

**τ encodes fragment周转动力学 — how quickly cfDNA fragments change in the bloodstream.**

```
Low τ  →  fast turnover  →  higher nuclease activity OR more open chromatin
High τ →  slow turnover  →  stable nucleosome structure, less open chromatin
```

**Why does Prostate have lower τ?**

Hypothesis: Prostate tumors may have elevated nuclease activity or AR-driven chromatin remodeling. The androgen receptor is a major driver of Prostate cancer, and AR signaling involves extensive chromatin reorganization. This could produce cfDNA with faster fragment turnover — lower τ.

This is a testable biological hypothesis. Future work should assay nuclease activity in Prostate cancer plasma and correlate with τ values.

---

## Repository Structure

```
cfdna-tau-repository/
├── src/model/
│   └── ltc_cfdna_model.py    # CfC / LTC model definitions
├── scripts/paper/
│   ├── final_loso_evaluation.py      # LOSO evaluation across 4 studies
│   ├── cnn_tuning_cristiano.py         # Cristiano fold hyperparameter search
│   ├── tau_distribution_analysis.py   # τ signal significance analysis
│   └── adversarial_training.py        # Adversarial CfC (gradient reversal)
├── results/paper_comprehensive/
│   ├── comprehensive_results.json     # Full LOSO results
│   ├── tau_distributions.csv           # τ values for 1,106 samples
│   ├── ablation_results.json           # Cancer-study confound analysis
│   └── adversarial_training_results.json
├── docs/
│   └── LIMITATIONS.md                 # Full limitations discussion
├── requirements.txt
└── README.md
```

---

## Getting Started

```bash
git clone https://github.com/YOUR_HANDLE/cfdna-tau-repository.git
cd cfdna-tau-repository
pip install -r requirements.txt

# Run LOSO evaluation
python scripts/paper/final_loso_evaluation.py

# Reproduce Cristiano AUC=0.91 result
python scripts/paper/cnn_tuning_cristiano.py
```

---

## What This Work Contributes

1. **Evidence that τ-distribution features carry cancer-relevant biological signal** (p=2×10⁻⁸⁷, within-study)

2. **A hypothesis about τ and chromatin/nuclease biology in Prostate cancer** — testable with independent cohorts and nuclease assays

3. **Documentation of the Cancer-Study Confounding problem** in merged public cfDNA datasets — this is a field-wide issue that future dataset construction should address

4. **Open code** for CfC-based fragmentomics analysis — reproducible, MIT licensed

---

## Honest Scope

We are **not** claiming:
- Clinical validity or diagnostic use
- Cross-institution generalization
- A mechanistic proof of τ biology

We **are** claiming:
- Within a single processing batch, τ features distinguish Prostate from Healthy (p=2×10⁻⁸⁷)
- CfC trained on τ achieves AUC=0.91 on Cristiano CRC vs Healthy
- Cancer-Study Confounding is present in merged public cfDNA datasets — it limits what we can conclude

Full limitations: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)

---

## External Validation Needed

This is the most important open question: **does τ-based cancer detection work on independent data?**

We are seeking collaborators with:
- Independent cfDNA fragmentomics datasets
- Multiple cancer types collected at different institutions
- Raw or processed fragment length profiles

If you have such data, please open an issue or contact us.

---

## Citation

```bibtex
@misc{cfdna_tau_2026,
  title={cfDNA τ: Fragment Time Constants Encode Tumor Biology},
  author={Parhat Kaysar},
  year={2026},
  note={Exploratory research}
}
```

---

## License

MIT. See [`LICENSE`](LICENSE).

---

<p align="center">
  <em>τ encodes tumor biology. Cross-study signal is the next frontier.</em>
</p>
