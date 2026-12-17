# Response to the six reviewer comments

## 1. Evaluation leakage and privacy

We now distinguish the proposed allocation from the historical evaluation. The target split is 235 training forms (4,230 crops), 50 validation forms (900 crops) and 50 test forms (900 crops). A form-level split allows a bilingual writer to appear in more than one partition. The original manifest is unavailable, so we cannot claim writer independence. The reported count of 180 writers also needs reconciliation with 211 English forms if each person completed at most one form per language.

Section 2.5 specifies that only training text is used for vocabulary selection. The manuscript states that names were used with consent and other particulars were fabricated. The revised examples use redactions. The original vocabulary provenance and a writer-disjoint evaluation remain unverified.

## 2. Controlled ablations

We added a separate four-epoch study on 528 local crops using a learning rate of 0.00002. Training, validation and test partitions contained 368, 85 and 75 crops from 27, 6 and 5 forms. The starting checkpoint may have seen these forms previously.

| Configuration | CER (%) | WER (%) |
|---|---:|---:|
| Starting checkpoint | 36.90 | 81.73 |
| Decoder only (0+4) | 37.97 | 82.69 |
| Full fine-tuning (24+12) | 35.70 | 77.88 |
| Selective (4+4) | 40.91 | 85.58 |
| Selective with augmentation | 39.04 | 82.69 |
| Selective with augmentation and nine new tokens, uniform initialization | 66.98 | 95.19 |
| Selective with augmentation and nine new tokens, Gaussian initialization | 38.24 | 85.58 |

Full fine-tuning produced the lowest errors. Augmentation lowered selective CER by 1.87 percentage points. Gaussian initialization performed better than uniform initialization, but compared with the unchanged vocabulary it reduced CER by 0.80 points and raised WER by 2.89 points. We have removed the claim of guaranteed faster convergence. These results do not establish the effect of each component on the full HA-335 corpus.

## 3. Baseline comparability

### Pretrained baseline in Section 3

We identify the zero-shot recognizer as **microsoft/trocr-large-handwritten**. It processed text crops localized by YOLOv11 without task-specific fine-tuning or vocabulary expansion. The preliminary run yielded approximately 50% recognition accuracy. Separate CER and WER were not logged, and the original sample list is unavailable. We therefore exclude this estimate from the quantitative comparison.

### Prior English-only baselines and local comparison

Section 3 now presents the earlier English-only results in a dedicated table. Those runs did not include Hindi forms. A dash indicates an unreported metric.

| Prior pipeline | CER (%) | WER (%) | CRR (%) | WRR (%) |
|---|---:|---:|---:|---:|
| YOLOv8 + PaddleOCR | — | 40.90 | — | 59.10 |
| YOLOv8 + TrOCR-base | — | 35.90 | — | 64.10 |
| YOLOv8 + EasyOCR | — | 29.55 | — | 70.45 |
| YOLOv8 + FFTCA-TrOCR | 13.89 | 17.26 | 86.11 | 82.74 |

In a separate local evaluation, we used the same 80 crops from 35 forms for all three configurations. The split was made by crop, so it does not establish independence by form or writer.

| Recognizer | CER (%) | WER (%) | Seconds per crop |
|---|---:|---:|---:|
| DANCE-TrOCR, beam width 5 | 50.17 | 93.33 | 0.463 |
| DANCE-TrOCR, greedy | 57.27 | 91.67 | 0.372 |
| EasyOCR, English and Hindi | 102.14 | 185.00 | 0.073 |

On these crops, DANCE-TrOCR with beam width 5 reduced CER by **51.97 percentage points** relative to EasyOCR (102.14% versus 50.17%). It took 0.463 seconds per crop compared with 0.073 seconds for EasyOCR. Insertions can push edit rates above 100%.

### Scope of Table 3

We revised the caption and discussion of Table 3 to explain that the studies used different datasets, scripts, sample sizes and metrics. The table provides context and cannot establish a ranking. A direct comparison on the same held-out HA-335 forms, including the zero-shot checkpoint and competing recognizers, remains outstanding.

## 4. Detection, recognition and uncertainty

We replaced the ambiguous detection accuracy label with the metric plotted in Figure 7. Near the final epoch, validation precision approaches 100%, recall is approximately 91%, mAP at IoU 0.50 is approximately 96%, and mAP averaged over IoU thresholds 0.50 through 0.95 is approximately 66%. These are visual estimates. The graph does not establish an exact confidence cutoff, matching implementation or independent test score.

| Crop group | CER (%) | WER (%) | Accuracy (%) |
|---|---:|---:|---:|
| English | 2.9 | 8.1 | 94.5 |
| Hindi | 6.1 | 10.3 | 91.8 |
| Bilingual | 4.8 | 9.2 | 93.0 |

The overall accuracy equation averages character and word recognition rates equally. The bilingual score is (95.2 + 90.8) / 2 = 93.0%. English and Hindi CER were derived from rounded accuracy and WER. The bilingual row reproduces the original aggregate. Raw edit counts and language weights are unavailable. Crop scores do not account for missed boxes. End-to-end error rates and variation across repeated runs remain unmeasured.

## 5. Implementation and reproducibility

The recognizer starts from microsoft/trocr-large-handwritten. The training configuration specifies up to 50 epochs, batch size 4, four accumulation steps, effective batch size 16, peak learning rate 0.00002, 150 warmup steps and label smoothing 0.1. The local checkpoint has 558.2 million parameters, of which 169.0 million are trainable under selective fine-tuning. Its tokenizer has 50,265 base entries and one additional ID. The nine tokens in the local ablation were a separate expansion.

SpatialBandSort groups boxes into horizontal bands using half the mean box height and sorts each band from left to right. ClassifyField maps each region to a form field using spatial templates. The timings in response 3 cover recognition only. The detector plot spans approximately 260 epochs. The exact YOLOv11 variant, completed recognition training duration, original token additions and public code link remain unverified.

## 6. Writing and figures

The revised manuscript uses HA-335 consistently and corrects the spelling errors and bilingual caption. Section 2.5 identifies Devanagari characters by Unicode code point and includes glyph examples when a supported XeLaTeX font is available. Figure 4 covers detection, augmentation and Gaussian initialization. Figure 7 now uses the full column width and its caption identifies the detector metrics and maps the box, classification and distribution focal losses to the training objective.

