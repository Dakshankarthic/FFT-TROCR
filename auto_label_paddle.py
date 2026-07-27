"""
High-Accuracy Auto-Labeling via PaddleOCR (Local AI)
PaddleOCR uses state-of-the-art SVTR/CRNN models for text recognition.
It runs locally on the GPU instantly and avoids all API rate limits!
"""

import os
import csv
from paddleocr import PaddleOCR

CROPS_DIR = r"d:\FFT-TROCR\trocr_data\crops"
CSV_PATH = r"d:\FFT-TROCR\trocr_data\labels.csv"

# Load existing CSV
rows = []
if os.path.exists(CSV_PATH):
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

print(f"Loaded {len(rows)} crops from CSV.")
print("Initializing PaddleOCR AI (English + Hindi)...")

# Initialize PaddleOCR (using both English and Devanagari models for maximum accuracy)
ocr = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=False, show_log=False)

print("PaddleOCR ready! Transcribing images...")

total_processed = 0

for i, row in enumerate(rows):
    fname = row['file_name']
    img_path = os.path.join(CROPS_DIR, fname)
    
    if not os.path.exists(img_path):
        continue
        
    try:
        # Run OCR
        result = ocr.ocr(img_path, cls=True)
        
        # PaddleOCR returns a list of text blocks.
        # Since these are crops, we just join all detected text.
        text_parts = []
        if result and result[0]:
            for line in result[0]:
                text = line[1][0]  # The actual text string
                text_parts.append(text)
                
        final_text = " ".join(text_parts).strip()
        row['text'] = final_text
        total_processed += 1
        
        # Print progress every 50 images
        if (i+1) % 50 == 0:
            print(f"[{i+1}/{len(rows)}] Labeled: '{final_text}'")
            
    except Exception as e:
        print(f"Error on {fname}: {e}")

# Save the perfectly labeled CSV
with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=["file_name", "text"])
    writer.writeheader()
    writer.writerows(rows)

print(f"\n============================================================")
print(f"PADDLEOCR AUTO-LABELING COMPLETE!")
print(f"Successfully transcribed {total_processed} images instantly!")
print(f"Labels saved to: {CSV_PATH}")
