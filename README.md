# A good AUC can hide unsafe screening decisions: a stress test of diabetic retinopathy AI (pilot)

## Why this matters
Diabetic retinopathy (DR) is a leading cause of preventable sight loss. AI grading could help screening reach more people, especially with low-cost cameras. But photographs taken in practice are often blurred, dark or unevenly lit. If a poor photograph hides the signs of disease, a model may label a diseased eye as healthy, and treatment may be delayed.

## Questions
1. Does a model with a high AUC still make safe screening decisions when photograph quality is poor?
2. Can a separate quality check prevent unsafe decisions, and at what cost in human grading work?

## Method (version 2, ten data splits)
1. **Data:** APTOS 2019 Blindness Detection, 3,662 labelled fundus photographs graded 0 to 4. Task: referable DR (grade 2 or above) against non-referable.
2. **Leak-free splits:** identical photographs (found by file checksum) and similar-looking photographs (found by perceptual hash) are kept in the same split. Development 70%, calibration 15%, test 15%. The whole study is repeated on ten random splits.
3. **Model:** ensemble of five ImageNet-pretrained ResNet50 models (384 × 384 pixels, five-fold cross-validation).
4. **Screening decisions:** class-conditional (Mondrian) conformal prediction, with target coverage of 90% for non-referable and 95% for referable eyes. A photograph is cleared automatically only when "non-referable" is the only plausible label; otherwise it is referred or sent to a human grader.
5. **Stress test:** five simulated corruptions at three strengths: defocus blur, under-exposure, uneven illumination, JPEG compression and sensor noise.
6. **Quality checks:** five checks compared: simple image statistics, ensemble disagreement, and Mahalanobis distance on features from the fine-tuned model, a frozen ImageNet network and the frozen retinal foundation model RETFound. Each alarm limit is set at the 95th percentile of clean calibration photographs. A photograph that raises an alarm goes to a human grader.
7. **Outcomes:** share of referable eyes wrongly cleared, share of all photographs cleared automatically, AUC, with 1,000 bootstrap samples for confidence intervals within each split.

## Results (median across ten splits, range in brackets)

| Result | Value |
|---|---|
| Test AUC, original photographs | 0.984 (0.978 to 0.990) |
| Photographs cleared automatically, original photographs | 54.6% (48.4% to 58.1%) |
| Referable eyes wrongly cleared, original photographs | 1.8% (0.4% to 5.4%) |
| Medium blur: AUC and referable eyes wrongly cleared | AUC 0.950, yet 44.3% wrongly cleared |
| Strong blur: referable eyes wrongly cleared | 92.4% (3.1% to 100%); at least 69% in 9 of 10 splits |
| Strong blur and noise, with an image statistics, ImageNet or RETFound check | 0% wrongly cleared in all ten splits |
| Strong blur, with ensemble disagreement as the check | 84.3% (3.1% to 97.8%) still wrongly cleared |
| Mild noise, RETFound check vs image statistics | 13.1% (2.7% to 23.8%) missed vs 0% |
| Mild blur: photographs cleared automatically | 59.5% without a check, 0% with the image statistics or RETFound check |

### What this suggests
- **A high AUC does not mean safe decisions.** Under medium blur the AUC was still 0.950, but almost half of referable eyes were cleared as healthy.
- **A separate quality check can prevent this,** but no check was best for every problem. Simple image statistics did as well as RETFound for strong blur and noise, and better for mild noise, but hardly detected JPEG compression.
- **Safety has a cost.** On original photographs, the image statistics check changed the share cleared automatically only from 54.6% to 52.5%, but with mild blur it sent every photograph to a person.

## Limitations
One public dataset, so results may differ with other clinics, cameras and patients. Corruptions are simulated; real poor-quality photographs may look different. The image statistics were chosen knowing which corruptions would be simulated, which may favour that check. Some labels are unreliable: in 30 of 123 groups of identical photographs, the copies had different grades. The ten splits reuse the same photographs, so they show variation but are not ten independent studies.

## Files
- `retina_uncertainty_pilot_v2.ipynb`: main notebook (version 2). It saves charts only, with no eye photographs.
- `results/run1_splits_42_1_2/` and `results/run2_splits_3_to_9/`: summary results and charts from the two Kaggle runs (splits 42, 1 and 2, then splits 3 to 9).
- `results/retina_results_all_10_splits.csv`: the two runs combined (ten splits). All medians in this README come from this file.
- `retina_uncertainty_pilot.ipynb`: earlier version 1 (one split). Figures that showed APTOS photographs have been removed from it.
- `figures/`: charts from version 1 only.

## How to run
Open the notebook on Kaggle, add the *APTOS 2019 Blindness Detection* competition data as input, set GPU T4 and Internet on, set `QUICK_TEST = False`, then Run All. The two runs used `SPLIT_SEEDS = [42, 1, 2]` and `SPLIT_SEEDS = [3, 4, 5, 6, 7, 8, 9]`.

## Data
APTOS 2019 photographs are available from Kaggle under the competition rules. No photographs are included in this repository.

## Related work by me
- Uncertainty-aware MGMT prediction from brain MRI: https://github.com/nishikant1744/mgmt-uncertainty-pilot
- LLM confidence pilot: https://github.com/nishikant1744/llm-confidence-pilot
- Grounded medical RAG with answer verification: https://github.com/nishikant1744/grounded-medical-rag

RETFound weights: Zhou et al., *Nature* 2023 (CC BY-NC 4.0), used for research only.
