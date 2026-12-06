# Trustworthy diabetic retinopathy screening from fundus photographs (pilot)

## Why this matters
Diabetic retinopathy (DR) is a leading cause of preventable sight loss. Screening works, but many people with diabetes are never screened because trained graders and fundus cameras are scarce. AI grading combined with low-cost handheld or smartphone cameras could close this gap. However, these cameras often produce blurred, dark or unevenly lit photographs, and a model that grades a poor photograph with false confidence could clear an eye that needs treatment.

## Question
Can a deep learning model grade referable DR from a fundus photograph **and** recognise when its answer should not be trusted, both when the case is borderline and when the photograph itself is poor?

## Method
1. **Data:** APTOS 2019 Blindness Detection (3,662 fundus photographs, Aravind Eye Hospital, India, grades 0 to 4). Task: referable DR (grade 2 or above) against non-referable.
2. **Leak-free split:** near-duplicate photographs are found with a perceptual hash of the vessel detail and kept together in one split (development 70%, calibration 15%, test 15%).
3. **Model:** 5-model deep ensemble of ImageNet-pretrained ResNet50 (384×384, 5-fold cross-validation).
4. **Uncertainty:** ensemble disagreement, calibration (ECE), split conformal prediction (α = 0.10), and class-conditional (Mondrian) conformal prediction with α = 0.05 for referable eyes.
5. **Screening view:** share of photographs auto-cleared (grader workload saved) and number of referable eyes missed.
6. **Stress test:** defocus blur, under-exposure, uneven illumination, JPEG compression and sensor noise, applied inside the retina.
7. **Runtime quality monitor:** Mahalanobis distance on deep features (PCA 32, Ledoit–Wolf), alarm at the 95th percentile of calibration scores; compared with ensemble disagreement and low confidence.
8. **Foundation model comparison:** frozen RETFound (ViT-L, retinal MAE pre-training) against frozen ImageNet ResNet50 features, for grading and for detecting poor photographs.
9. **Explanation:** Grad-CAM.

## Results
Test set: 546 photographs, 222 referable. Possible duplicates (181 groups, 398 photographs) were kept in the same split.

### 1. On clean photographs the system works well
| Metric | Value |
|---|---|
| Test AUC (5-model ensemble) | 0.983 |
| Calibration error (ECE) | 0.027 |
| Photographs auto-cleared, Mondrian conformal (grader workload saved) | 54.6% |
| Referable eyes auto-cleared (missed) | 5 of 222 (system sensitivity 97.7%) |
| Coverage for referable eyes (target 95%) | 95.0% |

All grade 0 photographs were auto-cleared and all grade 3 photographs were referred. Grade 1 (mild), the borderline case, was split: 56% cleared, 30% referred, 14% uncertain. On this test set, standard conformal prediction missed 3 referable eyes and Mondrian missed 5; the Mondrian guarantee holds on average, not for every test set.

![Conformal screening](figures/conformal_screening.png)

### 2. Blurred and noisy photographs are graded as healthy, with confidence
The ranking quality (AUC) stays deceptively high, but the predictions shift towards "non-referable", so the conformal rule clears eyes that need treatment.

| Corruption (strongest level) | Test AUC | Photographs auto-cleared | Referable eyes missed (of 222) |
|---|---|---|---|
| None | 0.983 | 54.6% | 5 |
| Defocus blur, σ = 8 px | 0.906 | 97.6% | 209 |
| Sensor noise, σ = 0.15 | 0.759 | 97.3% | 208 |
| Under-exposure, ×0.25 | 0.980 | 52.2% | 3 |
| Uneven illumination, 0.8 | 0.983 | 55.1% | 6 |
| JPEG, quality 5 | 0.726 | 0.2% | 0 (the model becomes uncertain and refers everything) |

The lesson: **a good AUC does not mean a safe screening system.** Blur removes the small lesions the model relies on, and the model reads their absence as a healthy eye.

### 3. The fine-tuned model's own features make a weak quality monitor
A Mahalanobis monitor on the ensemble's features (5% false alarms on clean photographs) helped with noise (missed referable eyes 208 → 100) but flagged only 34% of the most blurred photographs (209 → 189 missed).

![Stress test and monitor](figures/stress_monitor.png)

### 4. A retinal foundation model gives a much better quality monitor
The same monitor built on **frozen** features, strongest corruption level, detection AUROC (1.0 = perfect separation of corrupted from clean photographs):

| Corruption | ImageNet ResNet50 (frozen) | RETFound ViT-L (frozen) |
|---|---|---|
| Defocus blur | 1.000 | 1.000 |
| Under-exposure | 0.659 | **0.992** |
| Uneven illumination | 0.609 | **0.942** |
| JPEG compression | 1.000 | 1.000 |
| Sensor noise | 0.999 | 0.999 |
| Clean false alarms | 5.3% | 5.7% |

RETFound features also kept grading far more robust to blur (linear probe AUC 0.904 at σ = 8 px, against 0.418 for ImageNet features), with similar clean AUC (0.980 against 0.976).

### 5. Grad-CAM
For confident referable eyes the model looks at exudates and haemorrhages. For some confident non-referable and uncertain photographs it highlights the black corners or the bright rim of the image, which are not clinical features.

![Grad-CAM](figures/gradcam.png)

### What this suggests
Fine-tuning makes a model accurate on clean data but blind to image quality. A frozen retinal foundation model is a better gatekeeper: check the photograph with RETFound features first, and only trust the grade if it passes. Testing this combined system on real poor-quality photographs is the next step.

## Limitations
Single public dataset from one hospital network; no patient IDs, so only near-identical photographs could be grouped, and the hash also grouped some unrelated photographs (this makes the split stricter, not leakier). Labels come from a single grading. Corruptions are synthetic; real handheld-camera photographs and external datasets (IDRiD, Messidor-2, EyePACS) are the next step. Test set of 546 photographs, one random split, so the numbers have uncertainty that is not shown. The RETFound monitor was evaluated separately and not yet combined with the ensemble's screening decisions.

## How to run
Open `retina_uncertainty_pilot.ipynb` (saved with all outputs) on Kaggle, join the *APTOS 2019 Blindness Detection* competition and add it as input, set GPU T4 and Internet on, then Run All. Results are saved to `results.json`, `stress_monitor.csv`, `frozen_comparison.csv` and `figures/`.

## Related work by me
- Uncertainty-aware MGMT prediction from brain MRI: https://github.com/nishikant1744/mgmt-uncertainty-pilot
- LLM confidence pilot: https://github.com/nishikant1744/llm-confidence-pilot
- Grounded medical RAG with answer verification: https://github.com/nishikant1744/grounded-medical-rag

RETFound weights: Zhou et al., *Nature* 2023 (CC BY-NC 4.0), used for research only.
