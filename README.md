
# Predicting Diabetes from Routine Clinical Measurements

**Regularized linear models, kernel SVMs, and the bias–complexity tradeoff**

---

## Overview

Can eight routine clinical measurements predict whether a patient has diabetes, and does a flexible model (an RBF-kernel SVM) beat a simple regularized linear one?

This project compares a majority-class baseline, L2-regularized logistic regression, a linear SVM, and an RBF-kernel SVM on the Pima Indians Diabetes Database. The focus is on **careful evaluation** (no data leakage, one-time use of the test set) and on interpreting the results with learning-theory ideas: overfitting, the bias–complexity tradeoff, regularization, margins, and sample complexity.

### Key findings

- All three learned models reach a **cross-validated ROC-AUC of about 0.85** (test 0.81–0.82), far above the baseline (0.50).
- **More flexibility did not help.** The tuned RBF SVM chose an almost linear boundary; making it more flexible drove training AUC to 1.00 while validation AUC fell to 0.51.
- **Logistic regression converged with about 175 training patients**, so its limits come from the features, not the sample size.
- **The decision threshold mattered most.** Lowering it from 0.5 to 0.3, chosen on training data only, raised test recall from **0.48 to 0.81**.
- **Glucose and BMI** drive the predictions; insulin and blood pressure add almost nothing.

---

## Repository structure

```
├── README.md
├── Predicting_Diabetes_from_Routine_Clinical_Measurements_Regularized_Linear_Models,_Kernel_SVMs,_and_the_Bias–Complexity_Tradeoff.ipynb  # full analysis, runs top to bottom (~25 s)
├── Alex Manjoro pima Report.pdf # written report
├── pima-indians-diabetes.csv            # dataset (see Data section)
└── figures/                             # plots used in this README
```

## Data

| | |
|---|---|
| **Source** | Pima Indians Diabetes Database, National Institute of Diabetes and Digestive and Kidney Diseases; downloaded from [Kaggle](https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv) |
| **Population** | Women of Pima Indian heritage, aged 21+, near Phoenix, Arizona |
| **Size** | 768 patients, 8 numeric features, no duplicate rows |
| **Label** | 1 = tested positive for diabetes (WHO criteria), 0 = negative |
| **Class balance** | 500 negative (65.1%), 268 positive (34.9%) |

**Features:** number of pregnancies, plasma glucose (2-hour oral glucose tolerance test), diastolic blood pressure, triceps skin-fold thickness, 2-hour serum insulin, BMI, diabetes pedigree function (family history score), and age.

<p align="center"><img src="figures/fig1_class_balance.png" width="420" alt="Class balance: 500 without diabetes, 268 with diabetes"></p>

Because of the imbalance, always predicting "no diabetes" is 65% accurate while finding no cases, so accuracy alone is misleading.

### Impossible zero values

| Feature | Zeros, n (%) |
|---|---|
| Glucose | 5 (0.7%) |
| Blood pressure | 35 (4.6%) |
| Skin thickness | 227 (29.6%) |
| Insulin | 374 (48.7%) |
| BMI | 11 (1.4%) |

A zero is physically impossible for these features, so the zeros are missing values. 376 rows (49%) have at least one.

### Preprocessing

- Impossible zeros → missing values.
- **Median imputation** (robust to the skewed insulin values) instead of dropping 49% of the rows.
- **Standardization** (mean 0, SD 1), which SVMs and regularized models need.
- Both steps run **inside a scikit-learn `Pipeline`**, so they are learned from training folds only and nothing leaks from validation or test data.

---

## Methods

- **Split:** stratified 80/20 train/test (614 / 154 patients). The test set is used **once**, at the end.
- **Tuning:** 5-fold stratified cross-validation on the training set, scored by ROC-AUC.

| Model | Course concept | Tuned hyperparameters |
|---|---|---|
| Majority-class baseline | Baseline | – |
| Logistic regression (L2) | Convex surrogate loss + Tikhonov regularization | C = 1/λ, 10⁻³ to 10² |
| Linear SVM | Soft maximum margin, hinge loss | C, 10⁻³ to 10² |
| RBF-kernel SVM | Kernel trick | C (10⁻² to 10³) × γ (10⁻⁴ to 10¹) |

- **Metrics:** accuracy, precision, recall, F1, ROC-AUC on training and test data.
- **Curves:** validation curves (C for logistic regression, γ for the RBF SVM) and learning curves (training-set size).
- **Threshold:** the highest threshold with cross-validated recall ≥ 0.75 on the training set (selected: 0.30).

---

## Results

### Cross-validation (training set)

| Model | Selected hyperparameters | CV ROC-AUC | CV accuracy |
|---|---|---|---|
| Baseline | – | 0.500 ± 0.000 | 0.651 ± 0.002 |
| Logistic regression | C = 0.1 | 0.844 ± 0.016 | 0.780 ± 0.017 |
| Linear SVM | C = 0.01 | 0.846 ± 0.012 | 0.785 ± 0.013 |
| RBF SVM | C = 1000, γ = 0.0003 | 0.847 ± 0.016 | 0.795 ± 0.022 |

### Test set (default threshold 0.5)

| Model | Train acc. | Test acc. | Test precision | Test recall | Test F1 | Train AUC | Test AUC |
|---|---|---|---|---|---|---|---|
| Baseline | 0.651 | 0.649 | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 |
| Logistic regression | 0.790 | 0.688 | 0.565 | 0.481 | 0.520 | 0.851 | 0.810 |
| Linear SVM | 0.783 | 0.740 | 0.675 | 0.500 | 0.574 | 0.852 | 0.805 |
| RBF SVM | 0.793 | 0.701 | 0.591 | 0.481 | 0.531 | 0.856 | 0.817 |

All three learned models beat the baseline, but at the default threshold they miss about half of the diabetic patients.

### Validation curves

![Validation curves for logistic regression C and RBF SVM gamma](figures/fig2_validation_curves.png)

- **Left:** regularization barely matters for logistic regression. Only very strong regularization (C ≤ 10⁻³) causes mild underfitting.
- **Right:** the bias–complexity tradeoff. As γ grows, training AUC rises to 1.00 while validation AUC falls to 0.51: severe overfitting.

### Learning curves

![Learning curves for logistic regression and a flexible RBF SVM](figures/fig3_learning_curves.png)

- **Logistic regression:** the train–validation gap closes by about 175 patients. More data of the same kind would barely help.
- **Flexible RBF SVM (γ = 1):** a large gap remains even at 491 patients. A richer class needs far more data.

### Final model and decision threshold

The three models tied, so **logistic regression** was chosen: it is the simplest, gives probabilities, and is interpretable.

![Confusion matrices at thresholds 0.5 and 0.3](figures/fig4_confusion_matrices.png)

| Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.5 (default) | 0.688 | 0.565 | 0.481 | 0.520 |
| **0.3 (chosen on training CV)** | **0.727** | **0.579** | **0.815** | **0.677** |

Lowering the threshold finds **44 of 54** diabetic patients instead of 26, at the cost of 32 false alarms instead of 20.

### What the model relies on

<p align="center"><img src="figures/fig5_coefficients.png" width="600" alt="Standardized logistic regression coefficients"></p>

Glucose has by far the largest effect (1.02), followed by BMI (0.58), pregnancies (0.32), the pedigree function (0.21), and age (0.16).

---

## Discussion

- **Best model:** the cross-validated AUCs differ by 0.003, far less than the fold-to-fold SD (~0.015). By Occam's razor and structural risk minimization, the simplest model wins. This matches the literature: complex models added nothing over simple logistic models in the Framingham study, and a linear SVM beat an RBF SVM in Kaur & Kumari (2022).
- **Overfitting vs. test variability:** logistic regression did not overfit (CV accuracy 0.780 vs. training 0.790). Its lower test accuracy reflects the small test set: each of the 154 patients moves accuracy by 0.65 points.
- **Margins:** the linear SVM chose C = 0.01, a wide soft margin. That suits heavily overlapping classes.
- **Comparison with published work:** CV accuracy (0.78–0.80) matches the 76–78% reported by Smith et al. (1988) and Kumari & Chitra (2013).

### Limitations

- Small test set (154 patients) and a single train/test split.
- One population (Pima women aged 21+); results may not transfer to other groups.
- The label is largely defined by a glucose tolerance test, and the strongest feature comes from that test.
- Insulin and skin-fold thickness are heavily imputed.

### Next steps

- Repeated or nested cross-validation for confidence intervals.
- L1 regularization to drop weak features.
- A model without glucose, using only noninvasive measurements.
- Validation on a different population.

---

## References

- Kaur, H., & Kumari, V. (2022). Predictive modelling and analytics for diabetes using a machine learning approach. *Applied Computing and Informatics, 18*(1/2), 90–100. https://doi.org/10.1016/j.aci.2018.12.004
- kumargh. (n.d.). *Pima Indians Diabetes CSV* [Data set]. Kaggle. https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv
- Kumari, V. A., & Chitra, R. (2013). Classification of diabetes disease using support vector machine. *International Journal of Engineering Research and Applications, 3*(2), 1797–1801.
- Lindström, J., & Tuomilehto, J. (2003). The Diabetes Risk Score: A practical tool to predict type 2 diabetes risk. *Diabetes Care, 26*(3), 725–731. https://doi.org/10.2337/diacare.26.3.725
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Shalev-Shwartz, S., & Ben-David, S. (2014). *Understanding machine learning: From theory to algorithms.* Cambridge University Press.
- Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. In *Proceedings of the Annual Symposium on Computer Application in Medical Care* (pp. 261–265).
- Wilson, P. W. F., Meigs, J. B., Sullivan, L., Fox, C. S., Nathan, D. M., & D'Agostino, R. B., Sr. (2007). Prediction of incident diabetes mellitus in middle-aged adults: The Framingham Offspring Study. *Archives of Internal Medicine, 167*(10), 1068–1074. https://doi.org/10.1001/archinte.167.10.1068

---

