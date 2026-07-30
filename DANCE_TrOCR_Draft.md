# DANCE-TrOCR: Dual Attention Network with Character-level Enhanced OCR for Bilingual Handwritten Text Recognition

## 1. Abstract
Handwritten Text Recognition (HTR) for bilingual datasets presents unique challenges due to diverse morphological structures and limited availability of annotated data. This report introduces DANCE-TrOCR (Dual Attention Network with Character-level Enhanced OCR), a novel architecture fine-tuned from the base TrOCR model. By implementing a selective dual-unfreezing strategy, dynamic character-level token expansion, and a heavy data augmentation pipeline, the proposed model achieves robust generalization on noisy, real-world bilingual (English and Hindi) handwritten forms. A direct comparative analysis with the baseline FFTCA-TrOCR demonstrates significant architectural and methodological improvements.

## 2. Introduction
The transcription of digitized handwritten documents is often hindered by variations in penmanship, ink degradation, and irregular document alignment. Standard Optical Character Recognition (OCR) systems typically struggle with cursive and bilingual text where character boundaries are indistinct. 

Prior work on this specific dataset utilized FFTCA-TrOCR, which focused primarily on decoder-side adaptation. While effective for standard text, it exhibited limitations when confronted with heavy morphological noise and out-of-vocabulary Hindi characters. To address these bottlenecks, DANCE-TrOCR was developed. This approach re-engineers the fine-tuning paradigm to better capture low-level visual features while expanding the linguistic vocabulary space.

## 3. Proposed Methodology: DANCE-TrOCR

### 3.1 Selective Dual-Unfreezing Strategy
Unlike standard transfer learning approaches that freeze the entire vision encoder, DANCE-TrOCR employs a selective dual-unfreezing mechanism. The TrOCR architecture consists of a 24-layer Vision Transformer (ViT) encoder and a 12-layer RoBERTa decoder. 
In this methodology, the final 4 layers of the encoder and the final 4 layers of the decoder are simultaneously unfrozen during training. Unfreezing the deep encoder layers allows the model to adapt its visual attention to the specific stroke patterns of the target handwriting, rather than relying solely on pre-trained visual features optimized for generic datasets.

### 3.2 Dynamic Character-level Token Expansion
Bilingual HTR requires a vocabulary capable of representing multiple scripts. The base TrOCR tokenizer is optimized for English, leading to severe token fragmentation or `<unk>` (unknown) token assignments when encountering Devanagari (Hindi) script.
DANCE-TrOCR dynamically parses the training corpus to identify all unique characters. These characters are explicitly appended to the vocabulary space. To maintain pre-trained stability, the new token embeddings are initialized using a multivariate normal distribution derived from the mean and covariance of the existing English embeddings. This ensures the model does not suffer from catastrophic forgetting when learning the new script.

### 3.3 Heavy Augmentation Pipeline
To combat overfitting on the limited dataset (604 samples), a rigorous augmentation pipeline was integrated directly into the preprocessing phase. The pipeline simulates real-world document degradation:
- **Elastic Distortion**: Warps text to simulate varying writing speeds and angles.
- **Perspective Transform**: Simulates camera misalignment (up to 4% warp).
- **Gaussian Blur & Noise Injection**: Replicates out-of-focus scanning and sensor noise.
- **Random Erasing**: Drops small pixel patches to simulate ink smudges and paper degradation.

### 3.4 Optimization and Decoding
Training stability is maintained using Cosine Annealing with Warm Restarts, preventing the model from converging on local minima. Additionally, Label Smoothing (factor = 0.1) is applied to the cross-entropy loss function. This prevents the model from becoming overconfident in its predictions, which is crucial for ambiguous handwritten strokes. During evaluation, a Beam Search decoding strategy (width = 5) is utilized to find the most probable sequence, improving upon standard greedy decoding.

---

## 4. Comparative Analysis: DANCE-TrOCR vs. FFTCA-TrOCR

The development of DANCE-TrOCR was driven by specific failure points observed in the earlier FFTCA-TrOCR iteration. The table below outlines the core architectural and methodological differences between the two models.

| Feature | FFTCA-TrOCR (Old Model) | DANCE-TrOCR (New Model) | Impact on Performance |
| :--- | :--- | :--- | :--- |
| **Encoder Freezing** | 100% Frozen | Last 4 Layers Unfrozen | DANCE allows the vision encoder to learn specific stroke geometries of the current dataset. |
| **Decoder Freezing** | Last 2 Layers Unfrozen | Last 4 Layers Unfrozen | DANCE has higher capacity to model bilingual syntax and vocabulary. |
| **Vocabulary** | Base English Tokenizer | Dynamic Hindi + English Tokens | FFTCA failed on Hindi characters; DANCE explicitly models them without `<unk>` errors. |
| **Augmentation** | Light (Basic Rotation ±8°) | Heavy (Elastic, Perspective, Blur, Noise) | DANCE prevents overfitting on the extremely small 600-image dataset. |
| **Loss Function** | Standard Cross-Entropy | Cross-Entropy + Label Smoothing (0.1) | DANCE reduces overconfidence on ambiguous, messy handwriting. |
| **Decoding Strategy** | Greedy Decoding | Beam Search (Width = 5) | DANCE evaluates multiple sequence probabilities, reducing spelling errors. |
| **Learning Rate Schedule** | Linear Decay | Cosine with Warm Restarts | DANCE avoids getting stuck in local minima during optimization. |

### 4.1 Visual Feature Extraction
FFTCA-TrOCR treated the vision encoder as a static feature extractor. This assumption fails on heavily degraded handwritten forms, as the base model was trained on cleaner data. By unfreezing the final encoder blocks, DANCE-TrOCR shifts the burden of feature extraction, allowing the attention heads to dynamically adjust to the specific noise profiles of the current dataset.

### 4.2 Linguistic Modeling
The most significant limitation of FFTCA was its linguistic bottleneck. Relying on the base tokenizer resulted in poor Hindi recognition. DANCE-TrOCR resolves this by treating vocabulary expansion as a prerequisite to training, ensuring that both Devanagari and Latin scripts share an optimized embedding space.

## 5. Conclusion
DANCE-TrOCR represents a comprehensive upgrade over the baseline FFTCA-TrOCR architecture. By integrating dual-layer unfreezing, robust mathematical augmentation, and explicit bilingual token expansion, the model is significantly better equipped to handle the complexities of real-world, multi-script handwritten documents. This methodology provides a scalable framework for low-resource OCR tasks where data quality is highly variable.
