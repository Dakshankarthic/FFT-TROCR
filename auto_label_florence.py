"""
Auto-label using local Microsoft Florence-2-large model.
Florence-2 is a state-of-the-art vision model perfectly suited for OCR.
It runs entirely locally on your GPU, so there are no rate limits and no API costs!
"""

import os
import csv
import sys
import io
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from tqdm import tqdm

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Paths
CROPS_DIR = r"d:\FFT-TROCR\trocr_data\crops"
CSV_PATH = r"d:\FFT-TROCR\trocr_data\labels.csv"

# Load existing CSV
rows = []
if os.path.exists(CSV_PATH):
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
else:
    print("CSV not found!")
    sys.exit(1)

print(f"Loaded {len(rows)} crops from CSV.")
print("Loading Florence-2 model (this may take a minute on first run)...")

# Initialize Florence-2
device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "microsoft/Florence-2-large"

try:
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit(1)

print(f"Model loaded successfully on {device}!")

# Process crops
total_processed = 0
total_crops = len(rows)

for i, row in enumerate(tqdm(rows, desc="Transcribing with Florence-2")):
    fname = row['file_name']
    img_path = os.path.join(CROPS_DIR, fname)
    
    if not os.path.exists(img_path):
        continue
        
    try:
        image = Image.open(img_path).convert("RGB")
        # Florence-2 task prompt for pure OCR
        prompt = "<OCR>"
        
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=100,
                num_beams=3,
                early_stopping=False,
                do_sample=False
            )
            
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed_answer = processor.post_process_generation(generated_text, task=prompt, image_size=(image.width, image.height))
        
        # The output is a string under the <OCR> key
        transcription = parsed_answer.get('<OCR>', '').strip()
        
        row['text'] = transcription
        total_processed += 1
        
        # Save every 50 iterations to avoid losing progress
        if i % 50 == 0:
            with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=["file_name", "text"])
                writer.writeheader()
                writer.writerows(rows)
                
    except Exception as e:
        print(f"Error processing {fname}: {e}")

# Final save
with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=["file_name", "text"])
    writer.writeheader()
    writer.writerows(rows)

print(f"\n============================================================")
print(f"FLORENCE-2 AUTO-LABELING COMPLETE!")
print(f"Successfully transcribed {total_processed}/{total_crops} images!")
print(f"Labels saved to: {CSV_PATH}")
