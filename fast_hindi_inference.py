import os
import glob
import json
from PIL import Image
import numpy as np
import easyocr
from roboflow import Roboflow
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Configuration based on user's Roboflow screenshot
ROBOFLOW_WORKSPACE = "dk-nyqaq"
ROBOFLOW_API_KEY = "tZCHxWadc7wqitnu6MlT"
PROJECT_NAME = "text-nec7t"
MODEL_VERSION = 1
CONFIDENCE_THRESHOLD = 14
OVERLAP_THRESHOLD = 33

INPUT_DIR = r"d:\FFT-TROCR\Hindi HA data"
OUTPUT_JSON = r"d:\FFT-TROCR\hindi_english_results.json"

def sort_bounding_boxes(boxes):
    if not boxes: return []
    for box in boxes:
        box['x_min'] = box['x'] - (box['width'] / 2)
        box['y_min'] = box['y'] - (box['height'] / 2)
        box['x_max'] = box['x'] + (box['width'] / 2)
        box['y_max'] = box['y'] + (box['height'] / 2)
    boxes = sorted(boxes, key=lambda b: b['y_min'])
    lines = []
    current_line = [boxes[0]]
    avg_box_height = sum([b['height'] for b in boxes]) / len(boxes)
    y_threshold = avg_box_height * 0.5
    for box in boxes[1:]:
        if abs(box['y_min'] - current_line[0]['y_min']) < y_threshold:
            current_line.append(box)
        else:
            lines.append(current_line)
            current_line = [box]
    if current_line: lines.append(current_line)
    sorted_flat_boxes = []
    for line in lines:
        sorted_flat_boxes.extend(sorted(line, key=lambda b: b['x_min']))
    return sorted_flat_boxes

def main():
    print("Loading EasyOCR for Hindi and English...")
    reader = easyocr.Reader(['hi', 'en'], gpu=True)

    print(f"Connecting to Roboflow {PROJECT_NAME}/{MODEL_VERSION}...")
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(PROJECT_NAME)
    yolo_model = project.version(MODEL_VERSION).model

    image_paths = sorted(glob.glob(os.path.join(INPUT_DIR, "*.jpg")))
    print(f"Found {len(image_paths)} images.")

    all_results = {}

    for idx, img_path in enumerate(image_paths):
        base_name = os.path.basename(img_path)
        print(f"\n[{idx+1}/{len(image_paths)}] Processing {base_name}...")
        
        try:
            prediction = yolo_model.predict(img_path, confidence=CONFIDENCE_THRESHOLD, overlap=OVERLAP_THRESHOLD).json()
            predictions = prediction.get('predictions', [])
            sorted_boxes = sort_bounding_boxes(predictions)
            print(f"  Detected {len(sorted_boxes)} text regions.")
            
            original_img = Image.open(img_path).convert("RGB")
            
            page_results = []
            for i, box in enumerate(sorted_boxes):
                padding = 5
                x_min = max(0, int(box['x_min']) - padding)
                y_min = max(0, int(box['y_min']) - padding)
                x_max = min(original_img.width, int(box['x_max']) + padding)
                y_max = min(original_img.height, int(box['y_max']) + padding)
                
                crop_img = original_img.crop((x_min, y_min, x_max, y_max))
                
                # Transcribe with EasyOCR
                ocr_res = reader.readtext(np.array(crop_img), detail=0)
                text = " ".join(ocr_res)
                
                page_results.append({
                    "box_id": i + 1,
                    "x": box['x'], "y": box['y'], "width": box['width'], "height": box['height'],
                    "confidence": round(box['confidence'], 3),
                    "text": text
                })
                print(f"    Box {i+1}: '{text}'")
                
            all_results[base_name] = page_results
            
        except Exception as e:
            print(f"  Error processing {base_name}: {e}")

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nDone! Results saved to {OUTPUT_JSON}")

if __name__ == "__main__":
    main()
    