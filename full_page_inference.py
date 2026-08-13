import os
import sys
import torch
import pandas as pd
import numpy as np
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import easyocr

import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

TROCR_MODEL_DIR = "./dance_trocr_finetuned/final"
CSV_PATH = "./trocr_data/labels.csv"

def sort_boxes(boxes, img_h):
    if not boxes: return []
    boxes = sorted(boxes, key=lambda b: b[1])
    avg_height = sum(b[3] - b[1] for b in boxes) / len(boxes)
    y_threshold = avg_height * 0.5
    lines = [[boxes[0]]]
    for box in boxes[1:]:
        if abs(box[1] - lines[-1][0][1]) < y_threshold:
            lines[-1].append(box)
        else:
            lines.append([box])
    sorted_boxes = []
    for line in lines:
        line_sorted = sorted(line, key=lambda b: b[0])
        sorted_boxes.extend(line_sorted)
    return sorted_boxes

def main():
    if len(sys.argv) < 2:
        print("Usage: python full_page_inference.py <path_to_image>")
        sys.exit(1)
        
    IMAGE_PATH = sys.argv[1]
    if not os.path.exists(IMAGE_PATH):
        print(f"File not found: {IMAGE_PATH}")
        sys.exit(1)

    print("="*60)
    print("DANCE-TrOCR Full Page Inference (EasyOCR + TrOCR)")
    print("="*60)

    print("\n1. Loading EasyOCR (for word detection)...")
    reader = easyocr.Reader(['en'], gpu=True)

    print(f"\n2. Detecting words on image...")
    img = Image.open(IMAGE_PATH).convert("RGB")
    np_img = np.array(img)
    results = reader.readtext(np_img)
    
    boxes = []
    if results:
        for line in results:
            box_points = line[0]
            xs = [p[0] for p in box_points]
            ys = [p[1] for p in box_points]
            boxes.append((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))))
            
    print(f"   Found {len(boxes)} word crops.")
    if not boxes:
        print("No words detected!")
        return
        
    sorted_boxes = sort_boxes(boxes, img.height)
    
    crops = []
    padding = 3
    for x1, y1, x2, y2 in sorted_boxes:
        c_x1 = max(0, x1 - padding)
        c_y1 = max(0, y1 - padding)
        c_x2 = min(img.width, x2 + padding)
        c_y2 = min(img.height, y2 + padding)
        crops.append(img.crop((c_x1, c_y1, c_x2, c_y2)))

    print("\n3. Loading DANCE-TrOCR...")
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
    df_all = pd.read_csv(CSV_PATH).dropna(subset=['text'])
    unique_chars = set()
    for text in df_all['text'].astype(str).tolist():
        for char in text.strip():
            unique_chars.add(char)
            
    processor.tokenizer.add_tokens(sorted(list(unique_chars)))
    
    model = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print("\n4. Transcribing words using DANCE-TrOCR...\n")
    full_text = []
    for idx, crop in enumerate(crops):
        if crop.width < 5 or crop.height < 5: continue
        
        pixel_values = processor(images=crop, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model.generate(
                pixel_values, 
                max_new_tokens=64, 
                num_beams=5,
                early_stopping=True
            )
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        full_text.append(text)
        print(f"  Crop {idx+1:03d}/{len(crops)}: {text}")

    print("\n" + "="*60)
    print("FINAL FULL-PAGE TRANSCRIPTION:")
    print(" ".join(full_text))
    print("="*60)

if __name__ == "__main__":
    main()
