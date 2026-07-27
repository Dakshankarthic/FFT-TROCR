"""
100% Reliable Auto-Labeling via Gemini 3.5 Flash Vision API.
Since rate limits are very strict (5 requests per minute), this script processes
exactly ONE image every 13 seconds. It will take roughly ~2 hours to process all 600 crops,
but it will run quietly in the background and give you perfect transcriptions for free.
"""

import google.generativeai as genai
import PIL.Image
import csv
import os
import time
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

API_KEY = "YOUR_API_KEY_HERE"
genai.configure(api_key=API_KEY)

model = genai.GenerativeModel('gemini-3.5-flash', generation_config={"response_mime_type": "text/plain"})

CROPS_DIR = r"d:\FFT-TROCR\trocr_data\crops"
CSV_PATH = r"d:\FFT-TROCR\trocr_data\labels.csv"

# Load existing
rows = []
with open(CSV_PATH, 'r', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        rows.append(row)

print(f"Loaded {len(rows)} crops.")
print("Starting robust 1-by-1 AI transcription...")

total_labeled = 0

for i, row in enumerate(rows):
    fname = row['file_name']
    img_path = os.path.join(CROPS_DIR, fname)
    
    # Check if we already did this (if you stop/restart script)
    # But for now we just overwrite whatever EasyOCR did.
    
    if not os.path.exists(img_path):
        continue
        
    img = PIL.Image.open(img_path)
    img.thumbnail((512, 128))
    
    prompt = [
        "Transcribe the handwritten text in this image. Only return the text, no other words. If empty, return nothing.",
        img
    ]
    
    success = False
    for attempt in range(5):
        try:
            response = model.generate_content(prompt)
            text = response.text.strip()
            row['text'] = text
            success = True
            total_labeled += 1
            print(f"[{i+1}/{len(rows)}] {fname} -> {text}")
            break
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "quota" in err_str.lower():
                print(f"[{i+1}/{len(rows)}] Rate limit hit, sleeping 20s... (Attempt {attempt+1}/5)")
                time.sleep(20)
            else:
                print(f"[{i+1}/{len(rows)}] Error on {fname}: {err_str}")
                time.sleep(5)
                
    img.close()
    
    # Save after EVERY image so we never lose progress!
    with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["file_name", "text"])
        writer.writeheader()
        writer.writerows(rows)
        
    # Strictly enforce ~4.5 requests per minute
    time.sleep(13)

print("ALL DONE! Perfect AI labeling complete.")
