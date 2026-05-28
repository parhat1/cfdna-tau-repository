# LIMITATIONS — What We Cannot Claim

> *"An honest statement of what a thing is not is more valuable than a false claim to what it is."*

---

## The Core Limitation: Cancer-Study Confounding

This is the most important limitation of this study, and the one most likely to draw scrutiny.

**The Problem**: In our merged dataset, each cancer type originates from exactly one study:

| Cancer | Study | n |
|--------|-------|---|
| CRC | Cristiano_2019 | 158 |
| HCC | Jiang_2015 | 50 |
| Lung | Sun_2019 | 50 |
| Breast | Adalsteinsson_2017 | ~400 |
| Prostate | Adalsteinsson_2017 | ~200 |
| Healthy | Adalsteinsson_2017 | ~250 |

This means that any model — neural network or otherwise — trained to distinguish cancer from healthy on this data cannot distinguish **disease signal** from **study-specific batch effects**.

**What we know for certain**:
- The τ signal within Adalsteinsson_2017 (Prostate vs Healthy, p=2×10⁻⁸⁷) is real and cannot be explained by batch effects within that study
- This does not prove the signal generalizes across institutions

**What we cannot determine**:
- Whether the Cristiano AUC=0.91 reflects disease biology or Cristiano-specific artifacts
- Whether τ features trained on Adalsteinsson data would transfer toCristiano samples processed in a different lab

**Why this is not fatal**:
- Within-study signal (p=2×10⁻⁸⁷) establishes that τ distributions carry biological information
- The confounding is now documented — future dataset construction can explicitly design for it

---

## What We Are Not Claiming

1. **No clinical validity**. This is exploratory computational research. The models have not been validated on independent clinical cohorts.

2. **No diagnostic claim**. We are not claiming τ-based classifiers can diagnose cancer in patients. The AUC=0.91 is on a curated research cohort.

3. **No mechanism**. We observe τ differences between cancer and healthy, but we do not have mechanistic evidence linking τ to tumor biology. The relationship is correlational.

4. **No generalization proof**. Cross-study LOSO AUC ~0.40 means we cannot claim the model generalizes across institutions. We are explicitly NOT making this claim.

---

## What Would Fix This

1. **External validation dataset**: A dataset with the same cancer types (CRC, HCC, Lung) collected from a different institution, processed differently, would allow us to directly test cross-study generalization.

2. **Balanced multi-study dataset**: A dataset where each cancer type has samples from ≥2 independent studies — this would allow separation of disease signal from study artifact.

3. **Biological validation**: Independent measurement of τ-relevant biological parameters (e.g., nuclease activity assays) to establish mechanism, not just correlation.

---

## The Philosophical Framing

The cancer-study confounding we discovered is not a flaw in our data processing. It is a flaw in the **merged public data paradigm** for cfDNA fragmentomics.

When we train models on merged public datasets, we train them on the artifacts of how science is organized: each lab studies one or two cancer types, each cancer type is represented in one or two labs. The model learns to distinguish cancer types the same way it learns to distinguish labs — and we cannot tell which it is doing.

This is a **general problem** in computational oncology, not specific to this project. We hope that naming it clearly will help the field build better datasets for the future.

---

*Last updated: 2026-05-28*