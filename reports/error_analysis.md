# Error Analysis

This document provides a qualitative and quantitative analysis of model errors with the goal of understanding failure modes and potential clinical limitations.

---

## 1. Overview of Errors

Model predictions were analyzed on the held-out test set.
Errors are categorized into:
- False Positives (FP)
- False Negatives (FN)

Understanding these cases is critical in clinical settings where different error types may have different consequences.

---

## 2. False Positive Analysis

False positive cases correspond to samples where the model predicted a positive outcome, but the ground truth label was negative.

Observed patterns include:
- Images with visually ambiguous features
- Presence of artifacts or low image quality
- Tabular features close to clinical decision thresholds

These cases may lead to unnecessary clinical concern if deployed without safeguards.

---

## 3. False Negative Analysis

False negative cases correspond to samples where the model failed to detect a positive outcome.

Observed patterns include:
- Subtle imaging findings with low contrast
- Underrepresented patient subgroups
- Noisy or incomplete tabular clinical data

False negatives are particularly critical in clinical risk prediction tasks.

---

## 4. Representative Examples

Representative FP and FN examples were visually inspected using Grad-CAM heatmaps to assess whether the model focused on clinically plausible regions.

These visualizations suggest that, in some cases, the model relies on spurious correlations rather than clinically meaningful patterns.

---

## 5. Potential Sources of Error

Potential contributing factors include:
- Class imbalance
- Label noise inherent to retrospective clinical datasets
- Limited sample size for rare outcomes
- Domain shift between training and test samples

---

## 6. Implications for Model Improvement

Based on the error analysis, potential improvements include:
- Improved data augmentation strategies
- Incorporation of additional clinical features
- Calibration of prediction thresholds
- Model ensembling or uncertainty estimation

---

## 7. Clinical Considerations

The observed error patterns highlight the importance of human-in-the-loop validation and careful threshold selection when deploying such models in clinical practice.

This analysis reinforces that model predictions should be used to support, not replace, clinical decision-making.
