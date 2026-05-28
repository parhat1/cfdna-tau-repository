# LIMITATIONS

## The Cancer-Study Confounding Problem

**What we found**: In our merged dataset, each cancer type comes from exactly one study:

| Cancer | Study | n |
|--------|-------|---|
| CRC | Cristiano_2019 | 158 |
| HCC | Jiang_2015 | 50 |
| Lung | Sun_2019 | 50 |
| Breast | Adalsteinsson_2017 | ~400 |
| Prostate | Adalsteinsson_2017 | ~200 |
| Healthy | Adalsteinsson_2017 | ~250 |

**Why this matters**: Any model trained on this data learns to distinguish cancer types AND study origins simultaneously. We cannot separate disease signal from batch artifact.

**What we know is real**: The τ difference within Adalsteinsson_2017 (Prostate vs Healthy, p=2×10⁻⁸⁷) is genuine — all samples went through the same lab pipeline. This establishes that τ carries biological information.

**What we cannot determine**: Whether the Cristiano-AUC=0.91 reflects tumor biology or Cristiano-specific artifacts.

---

## What Would Fix This

1. **External validation dataset**: CRC samples from a second independent institution, processed differently
2. **Balanced multi-study data**: Each cancer type from ≥2 different labs
3. **Biological assays**: Independent measurement of nuclease activity in plasma samples

---

## What We Are Not Claiming

- No clinical diagnostic validity
- No proven cross-institution generalization
- No mechanistic proof of τ biology

The τ-and-chromatin hypothesis is a testable biological proposal — it is not established fact.

---

*Last updated: 2026-05-28*