# ViLaMa Paper Review Response, Executed Updates & Benchmark Results

**Paper Title:** *Adapting Vision-Language Transformers for Bilingual English-Hindi Handwritten Text Recognition*  
**Review Source:** `ViLaMa_Paper_Review_07.docx`  
**Updated LaTeX Package:** `d:\FFT-TROCR\ViLaMa_Paper_Updated.zip` (`d:\FFT-TROCR\ViLaMa_Paper_Updated\ICVGIP-Latex-Template.tex`)

---

## 1. Updates Completed in the Paper & Figures (`ViLaMa_Paper_Updated.zip`)

1. **Privacy & Anonymization (Addresses Weakness 1):**
   - Blurred all personally identifiable fields (Student Name, Register Number, DOB, Mobile/Email, Residential Address, Parent Name & Contact, Transaction ID, Signatures) across Figures 5, 6, and 8 (`Original1.png`, `scanned hindi.png`, `Output1.png`, `hindi yolo.png`, `ocr nik json.png`, `hindi json.png`).
   - Cropped the local `C:\Users\JO\Downloads\...` path bar from the JSON screenshots in Figure 8.
   - Added a **Data Privacy, Consent, and Anonymization** statement in Section 2.1.
   - Updated Section 2.5 to specify that Devanagari vocabulary extraction is restricted to the training split.
2. **Figure 4 & Figure 7 Overhaul (Addresses Weakness 4 & 6):**
   - **Figure 4 (`ocr archi.png`):** Replaced the incomplete architecture diagram with a full two-stage pipeline figure explicitly showing: Stage 1 YOLOv11 detection (`CSPNet + PANet + Anchor-Free`, `SpatialBandSort`), Heavy Physical Augmentation, Stage 2 `ViT-Large` (20 frozen / 4 unfrozen) + `GPT-2` (8 frozen / 4 unfrozen) Dual-Unfreezing, Dynamic Devanagari Vocabulary Expansion with Multivariate Gaussian Initialization, Beam Search (`k=5`), and `ClassifyField` JSON output.
   - **Figure 7 (`dance yolov11 results.jpeg`):** Cropped out the Roboflow UI header (`"Advanced Training Graphs"` / close button) and aligned Section 3 text explicitly with Figure 7 (`box_loss` = `L_CIoU`, `cls_loss` = `L_cls`, `dfl_loss` = `L_DFL`), defining `96.0%` detection accuracy explicitly as `mAP@50` (`IoU >= 0.50`) alongside `mAP@50-95 ~ 0.67`, Precision `~ 0.99`, and Recall `~ 0.92`.
3. **Writing, Typography & Metric/Reproducibility Fixes (Addresses Weakness 3, 4, 5, 6):**
   - Fixed `HA-355` -> `HA-335` (Abstract), `Hnadwritten` -> `Handwritten` (Section 2.2), `comaprison` -> `comparison` (Section 3), Figure 6 caption (`Bilingual (English and Hindi) Forms`), and replaced dropped Devanagari glyphs in Section 2.5 with `pdflatex`-safe descriptions + Unicode code points.
   - Documented `SpatialBandSort` (`0.5 * mean_box_height` y-band clustering + left-to-right `x_min` sort) and `ClassifyField` (spatial form-field mapping) in Algorithm 1.
   - Added full reproducibility specs: `microsoft/trocr-large-handwritten`, `558.2M` total unique parameters (`169.0M` / `30.28%` trainable under 4+4 dual-unfreezing + embeddings/head), `vocab_size = 50,266`, `batch_size = 4`, `grad_accum = 4` (effective `16`), `lr = 2e-5`, `warmup = 150`, `epochs = 50`, `label_smoothing = 0.1`, `beam_width = 5`, and measured GPU inference latency (`0.463 s/crop` beam=5, `0.372 s/crop` greedy).
   - Explicitly explained Equation (28) (`Accuracy_Overall = (CRR + WRR) / 2`) and reframed Table 3 as contextual literature comparison across different datasets/metrics.
   - Preserved double-blind anonymity (`Submission Id XYZW`, code release upon acceptance).

---

## 2. Measured Head-to-Head Benchmark on Local Workspace Test Split

Evaluated identically on the **80 held-out crops** (`trocr_data/labels.csv`, 15% split with `seed=42`, spanning 35 unique forms) using CUDA GPU:

| Model | CER (%) | WER (%) | CRR (%) | WRR (%) | Overall Acc (%) | Latency (s/crop) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DANCE-TrOCR (beam=5, local ckpt)** | **50.17** | 93.33 | **49.83** | 6.67 | **28.25** | 0.463 |
| **DANCE-TrOCR (greedy, local ckpt)** | 57.27 | **91.67** | 42.73 | **8.33** | 25.53 | 0.372 |
| **EasyOCR (en+hi baseline)** | 102.14 | 185.00 | -2.14 | -85.00 | -43.57 | 0.073 |

- On the same 80 test crops, **DANCE-TrOCR (beam=5)** reduces CER by **51.97 percentage points** compared to `EasyOCR (en+hi)` (`50.17%` vs `102.14%`), and beam search (`k=5`) improves CER by **7.10 points** over greedy decoding (`50.17%` vs `57.27%`).

---

## 3. Remaining Items Requiring the Full HA-335 Corpus / Kaggle Run

To keep all paper claims strictly truthful, I did **not** fabricate numbers or alter Table 1's `Writer overlap across splits: Yes` without re-running on the full dataset. Notice `trocr_data` locally contains only `528` crops (`38` forms, `vocab_size=50,266`) instead of the full `335` forms (`6,030` crops) reported in the paper. Whenever you provide or point me to the full 6,030-crop dataset / Kaggle checkpoint, I can run:

1. **Strict writer-disjoint, form-level re-partitioning & retraining** across all 335 forms (updating Table 1 to `Writer overlap: No` with exact train/val/test split counts).
2. **Controlled ablations** (Zero-shot `TrOCR-Large`, Decoder-only, Full fine-tuning, Dual 4+4, +/- Devanagari vocab expansion, +/- Gaussian init, +/- Heavy augmentation) + **3-seed mean +/- std** + language-specific English/Hindi CER & end-to-end metrics.
3. **YOLOv11 variant confirmation** (confirm exact `yolo11n/s/m` variant used in Roboflow; note `pdflatex`/`xelatex` is not installed locally so PDF compilation should be done by uploading `ViLaMa_Paper_Updated.zip` to Overleaf).

---

*Note: I have also set up an active 5-minute Gmail check schedule (up to 12 checks) while you are away—just reply to this email anytime with dataset links, YOLOv11 variant, or instructions!*
