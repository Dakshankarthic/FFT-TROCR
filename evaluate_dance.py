"""
DANCE-OCR Evaluation Script
Evaluates the DANCE-TrOCR model and compares with baselines.

Metrics: CER, WER, WRR (Word Recognition Rate), CRR (Character Recognition Rate)

Usage:
    python evaluate_dance.py
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os
import torch
import numpy as np
import pandas as pd
from datasets import Dataset, Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import evaluate
from tqdm import tqdm

# ═══════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════
DANCE_MODEL_PATH = "./dance_trocr_finetuned/final"  # Update after training
DATASET_CSV = "./trocr_data/labels.csv"
IMAGES_DIR = "./trocr_data/crops"
TEST_SPLIT = 0.15
SEED = 42

# Beam search during evaluation
BEAM_WIDTH = 5
MAX_NEW_TOKENS = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ═══════════════════════════════════════════════════════════════
# Load Dataset
# ═══════════════════════════════════════════════════════════════
print("Loading dataset...")
df = pd.read_csv(DATASET_CSV).dropna(subset=['text'])
df['text'] = df['text'].astype(str)
df = df[df['text'].str.strip() != '']
df['image'] = IMAGES_DIR + '/' + df['file_name']
df = df[df['image'].apply(os.path.exists)]

dataset = Dataset.from_pandas(
    df[['image', 'text']].reset_index(drop=True)
).cast_column("image", Image())

# Use the same split as training
test_dataset = dataset.train_test_split(test_size=TEST_SPLIT, seed=SEED)["test"]
print(f"Evaluation set: {len(test_dataset)} samples")

# ═══════════════════════════════════════════════════════════════
# Load Metrics
# ═══════════════════════════════════════════════════════════════
cer_metric = evaluate.load("cer")
wer_metric = evaluate.load("wer")


def evaluate_model(model, processor, dataset, model_name, use_beam=False):
    """
    Evaluate a model on the test dataset.
    Returns dict with CER, WER, WRR, CRR.
    """
    print(f"\n{'-'*50}")
    print(f"Evaluating: {model_name}")
    print(f"  Beam search: {'Yes (width=' + str(BEAM_WIDTH) + ')' if use_beam else 'No (greedy)'}")
    
    model.eval()
    preds, refs = [], []
    
    for item in tqdm(dataset, desc=f"  {model_name}"):
        pixel_values = processor(
            images=item["image"], return_tensors="pt"
        ).pixel_values.to(device)
        
        with torch.no_grad():
            if use_beam:
                generated_ids = model.generate(
                    pixel_values,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_beams=BEAM_WIDTH,
                    length_penalty=1.0,
                    early_stopping=True,
                )
            else:
                generated_ids = model.generate(
                    pixel_values,
                    max_new_tokens=MAX_NEW_TOKENS,
                )
        
        pred_text = processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        preds.append(pred_text)
        refs.append(item["text"])
    
    # Compute metrics
    cer = cer_metric.compute(predictions=preds, references=refs)
    wer = wer_metric.compute(predictions=preds, references=refs)
    
    crr = round((1 - cer) * 100, 2)
    wrr = round((1 - wer) * 100, 2)
    overall_acc = round((crr + wrr) / 2, 2)
    
    results = {
        "Model": model_name,
        "CER (%)": round(cer * 100, 2),
        "WER (%)": round(wer * 100, 2),
        "CRR (%)": crr,
        "WRR (%)": wrr,
        "Overall Accuracy (%)": overall_acc,
    }
    
    print(f"  CER: {results['CER (%)']:.2f}%")
    print(f"  WER: {results['WER (%)']:.2f}%")
    print(f"  CRR: {results['CRR (%)']:.2f}%")
    print(f"  WRR: {results['WRR (%)']:.2f}%")
    print(f"  Overall Accuracy: {results['Overall Accuracy (%)']:.2f}%")
    
    # Show some sample predictions
    print(f"\n  Sample Predictions:")
    for i in range(min(5, len(preds))):
        match = "OK" if preds[i].strip() == refs[i].strip() else "XX"
        print(f"    [{match}] GT: '{refs[i]}' | Pred: '{preds[i]}'")
    
    return results


# ---------------------------------------------------------------
# Evaluate DANCE-TrOCR
# ═══════════════════════════════════════════════════════════════
all_results = []

if os.path.exists(DANCE_MODEL_PATH):
    print(f"\nLoading DANCE-TrOCR from: {DANCE_MODEL_PATH}")
    # Rebuild processor from base model + dataset vocab (avoids tokenizer.json version mismatch)
    dance_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
    unique_chars = set()
    for text in df['text'].tolist():
        for char in str(text):
            unique_chars.add(char)
    dance_processor.tokenizer.add_tokens(sorted(list(unique_chars)))
    dance_model = VisionEncoderDecoderModel.from_pretrained(DANCE_MODEL_PATH).to(device)
    
    # Evaluate with beam search
    results_beam = evaluate_model(
        dance_model, dance_processor, test_dataset,
        "DANCE-TrOCR (beam=5)", use_beam=True
    )
    all_results.append(results_beam)
    
    # Evaluate with greedy (for comparison)
    results_greedy = evaluate_model(
        dance_model, dance_processor, test_dataset,
        "DANCE-TrOCR (greedy)", use_beam=False
    )
    all_results.append(results_greedy)
    
    del dance_model
    torch.cuda.empty_cache()
else:
    print(f"\n⚠ DANCE model not found at {DANCE_MODEL_PATH}")
    print("  Train it first: python train_dance_trocr.py")

# ═══════════════════════════════════════════════════════════════
# Evaluate Baselines (if available)
# ═══════════════════════════════════════════════════════════════

# --- Baseline: microsoft/trocr-base-handwritten (no fine-tuning) ---
try:
    print("\nLoading baseline: microsoft/trocr-base-handwritten...")
    base_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    base_model = VisionEncoderDecoderModel.from_pretrained(
        "microsoft/trocr-base-handwritten"
    ).to(device)
    
    results_base = evaluate_model(
        base_model, base_processor, test_dataset,
        "TrOCR-base (no fine-tune)", use_beam=False
    )
    all_results.append(results_base)
    
    del base_model
    torch.cuda.empty_cache()
except Exception as e:
    print(f"  Skipping baseline TrOCR-base: {e}")

# --- EasyOCR baseline ---
try:
    import easyocr
    print("\nEvaluating baseline: EasyOCR...")
    reader = easyocr.Reader(['en', 'hi'], gpu=torch.cuda.is_available())
    
    preds_easy, refs_easy = [], []
    for item in tqdm(test_dataset, desc="  EasyOCR"):
        img = item["image"]
        import numpy as np_
        results = reader.readtext(np.array(img), detail=0, paragraph=True)
        pred = " ".join(results).strip() if results else ""
        preds_easy.append(pred)
        refs_easy.append(item["text"])
    
    cer_easy = cer_metric.compute(predictions=preds_easy, references=refs_easy)
    wer_easy = wer_metric.compute(predictions=preds_easy, references=refs_easy)
    
    crr_easy = round((1 - cer_easy) * 100, 2)
    wrr_easy = round((1 - wer_easy) * 100, 2)
    results_easy = {
        "Model": "EasyOCR (en+hi)",
        "CER (%)": round(cer_easy * 100, 2),
        "WER (%)": round(wer_easy * 100, 2),
        "CRR (%)": crr_easy,
        "WRR (%)": wrr_easy,
        "Overall Accuracy (%)": round((crr_easy + wrr_easy) / 2, 2),
    }
    all_results.append(results_easy)
    print(f"  CER: {results_easy['CER (%)']:.2f}%, WER: {results_easy['WER (%)']:.2f}%, Overall Acc: {results_easy['Overall Accuracy (%)']:.2f}%")
    
    del reader
except Exception as e:
    print(f"  Skipping EasyOCR: {e}")

# ═══════════════════════════════════════════════════════════════
# Comparison Table
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("PERFORMANCE COMPARISON")
print("=" * 70)

if all_results:
    # Add paper results for reference
    paper_results = [
        {"Model": "YOLO-V8 + PaddleOCR (paper)", "CER (%)": "-", "WER (%)": 40.90, "CRR (%)": "-", "WRR (%)": 59.10},
        {"Model": "YOLO-V8 + TrOCR-base (paper)", "CER (%)": "-", "WER (%)": 35.90, "CRR (%)": "-", "WRR (%)": 64.10},
        {"Model": "YOLO-V8 + EasyOCR (paper)", "CER (%)": "-", "WER (%)": 29.55, "CRR (%)": "-", "WRR (%)": 70.45},
        {"Model": "YOLO-V8 + FFTCA-TrOCR (paper)", "CER (%)": 13.89, "WER (%)": 17.26, "CRR (%)": 86.11, "WRR (%)": 82.74},
    ]
    
    combined = all_results + paper_results
    
    df_results = pd.DataFrame(combined)
    # Sort by WRR descending
    df_results = df_results.sort_values("WRR (%)", ascending=False)
    
    print(df_results.to_string(index=False))
    
    # Save to CSV
    output_csv = os.path.join(os.path.dirname(DANCE_MODEL_PATH) if os.path.exists(DANCE_MODEL_PATH) else ".", "evaluation_results.csv")
    df_results.to_csv(output_csv, index=False)
    print(f"\nResults saved to: {output_csv}")
else:
    print("No models were evaluated. Train DANCE-TrOCR first!")

print(f"\n{'='*70}")
print("Evaluation Complete!")
print(f"{'='*70}")
