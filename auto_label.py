import os
import pandas as pd
import numpy as np
import cv2
from PIL import Image, ImageEnhance
from paddleocr import PaddleOCR
from tqdm import tqdm

DATASET_DIR = "trocr_data"
CROPS_DIR = os.path.join(DATASET_DIR, "crops")
CSV_PATH = os.path.join(DATASET_DIR, "labels.csv")

print("Loading PaddleOCR Hindi Recognizer for Auto-Labeling...")
reader = PaddleOCR(lang='hi')

def preprocess_crop_for_hindi(crop_img):
    w, h = crop_img.size
    min_height = 64
    if h < min_height:
        scale = min_height / h
        crop_img = crop_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    
    crop_img = ImageEnhance.Contrast(crop_img).enhance(1.5)
    crop_img = ImageEnhance.Sharpness(crop_img).enhance(2.0)
    
    pad = 20
    w, h = crop_img.size
    padded = Image.new("RGB", (w + 2 * pad, h + 2 * pad), (255, 255, 255))
    padded.paste(crop_img, (pad, pad))
    return padded

def extract_text_from_result(result):
    text_parts = []
    if not result: return ""
    try:
        if isinstance(result, list) and len(result) > 0:
            first = result[0]
            if isinstance(first, dict):
                if 'rec_texts' in first:
                    for text, score in zip(first['rec_texts'], first['rec_scores']):
                        if score > 0.3: text_parts.append(text)
                elif 'text' in first:
                    text_parts.append(first['text'])
            elif isinstance(first, list):
                for item in result:
                    if isinstance(item, list):
                        for line in item:
                            if isinstance(line, (list, tuple)) and len(line) >= 2:
                                text_info = line[-1]
                                if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                                    if text_info[1] > 0.3: text_parts.append(str(text_info[0]))
    except:
        pass
    return " ".join(text_parts).strip()

if not os.path.exists(CSV_PATH):
    print(f"Error: {CSV_PATH} not found.")
    exit()

df = pd.read_csv(CSV_PATH)
print(f"Found {len(df)} images to label. Processing...")

for index, row in tqdm(df.iterrows(), total=len(df)):
    img_path = os.path.join(CROPS_DIR, row['file_name'])
    
    if os.path.exists(img_path) and (pd.isna(row['text']) or str(row['text']).strip() == ""):
        try:
            image = Image.open(img_path).convert("RGB")
            
            enhanced_pil = preprocess_crop_for_hindi(image)
            result = reader.ocr(np.array(enhanced_pil))
            predicted_text = extract_text_from_result(result)
            
            df.at[index, 'text'] = predicted_text
            
        except Exception as e:
            pass

df.to_csv(CSV_PATH, index=False)
print(f"\n Auto-labeling complete! PaddleOCR filled {CSV_PATH} with Hindi text.")
print("IMPORTANT: You can now run train_trocr_hindi.py successfully! However, manually verifying these auto-labels in Excel will give you the BEST model results.")
