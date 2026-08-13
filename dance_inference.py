"""
DANCE-OCR Inference Pipeline
Full end-to-end pipeline: YOLOv11 Detection → DANCE-TrOCR Recognition → Confidence Refiner

Usage:
    python dance_inference.py
"""

import os
import json
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from roboflow import Roboflow
from confidence_refiner import refine_form_predictions

# ═══════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════

# Roboflow YOLO Detection
ROBOFLOW_WORKSPACE = "dk-nyqaq"
ROBOFLOW_API_KEY = "tZCHxWadc7wqitnu6MlT"
PROJECT_NAME = "ocr-ayc9e"
MODEL_VERSION = 2

# DANCE-TrOCR Model
MODEL_PATH = "./dance_trocr_finetuned/final"  # Update after training

# Input/Output
IMAGE_FOLDER = r"C:\Users\daksh\Downloads\deo"  # Update to your test images
OUTPUT_DIR = r"d:\FFT-TROCR\dance_results"
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "dance_results.json")
OUTPUT_LABEL_ANSWER = os.path.join(OUTPUT_DIR, "dance_label_answer.json")
INDIVIDUAL_DIR = os.path.join(OUTPUT_DIR, "individual_results")

# Beam search config
BEAM_WIDTH = 5
MAX_NEW_TOKENS = 64
LENGTH_PENALTY = 1.0

# Form field labels (top-to-bottom order on the form)
FORM_FIELD_LABELS = [
    "Name",
    "Register Number",
    "Department",
    "Date of Birth",
    "Blood Group",
    "Gender",
    "Mobile Number",
    "Email ID",
    "Identification Mark",
    "Guardian Name",
    "Guardian Phone",
    "Guardian Occupation / City",
    "Guardian State",
    "Relationship",
]

# ═══════════════════════════════════════════════════════════════
# Bounding Box Sorting (reading order)
# ═══════════════════════════════════════════════════════════════

def sort_bounding_boxes(boxes):
    """Sort detected boxes in reading order: top-to-bottom, left-to-right."""
    if not boxes:
        return []

    for box in boxes:
        box['x_min'] = box['x'] - (box['width'] / 2)
        box['y_min'] = box['y'] - (box['height'] / 2)
        box['x_max'] = box['x'] + (box['width'] / 2)
        box['y_max'] = box['y'] + (box['height'] / 2)

    boxes = sorted(boxes, key=lambda b: b['y_min'])

    if len(boxes) == 0:
        return []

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
            
    if current_line:
        lines.append(current_line)

    sorted_flat_boxes = []
    for line in lines:
        line_sorted = sorted(line, key=lambda b: b['x_min'])
        sorted_flat_boxes.extend(line_sorted)

    return sorted_flat_boxes


# ═══════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════

def main():
    # --- Setup ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(INDIVIDUAL_DIR, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # --- Load DANCE-TrOCR Model ---
    print(f"Loading DANCE-TrOCR model from: {MODEL_PATH}")
    processor = TrOCRProcessor.from_pretrained(MODEL_PATH)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_PATH).to(device)
    model.eval()
    print("DANCE-TrOCR model loaded successfully!")
    
    # --- Load YOLOv11 Detection Model ---
    print(f"Connecting to Roboflow YOLO model ({PROJECT_NAME})...")
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(PROJECT_NAME)
    yolo_model = project.version(MODEL_VERSION).model
    print("YOLO model connected!")
    
    # --- Get test images ---
    if not os.path.exists(IMAGE_FOLDER):
        print(f"ERROR: Image folder not found: {IMAGE_FOLDER}")
        print("Please update IMAGE_FOLDER in dance_inference.py")
        return
    
    image_files = sorted([
        f for f in os.listdir(IMAGE_FOLDER) 
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])
    print(f"\nFound {len(image_files)} images to process")
    
    # --- Process each image ---
    all_results = {}
    all_label_answer = {}
    
    for idx, fname in enumerate(image_files, 1):
        image_path = os.path.join(IMAGE_FOLDER, fname)
        print(f"\n{'='*60}")
        print(f"[{idx}/{len(image_files)}] Processing: {fname}")
        
        # Stage 1: YOLO Detection
        prediction = yolo_model.predict(image_path, confidence=50, overlap=30).json()
        predictions = prediction.get('predictions', [])
        print(f"  Stage 1 (YOLO): Detected {len(predictions)} handwritten regions")
        
        sorted_boxes = sort_bounding_boxes(predictions)
        
        original_img = Image.open(image_path).convert("RGB")
        annotated_img = original_img.copy()
        draw = ImageDraw.Draw(annotated_img)
        
        # Stage 2: DANCE-TrOCR Recognition with Beam Search
        raw_predictions = []
        
        for i, box in enumerate(sorted_boxes):
            padding = 15
            x_min = max(0, int(box['x_min']) - padding)
            y_min = max(0, int(box['y_min']) - padding)
            x_max = min(original_img.width, int(box['x_max']) + padding)
            y_max = min(original_img.height, int(box['y_max']) + padding)
            
            crop_img = original_img.crop((x_min, y_min, x_max, y_max))
            
            # DANCE: Beam search decoding
            pixel_values = processor(
                images=crop_img, return_tensors="pt"
            ).pixel_values.to(device)
            
            with torch.no_grad():
                generated_ids = model.generate(
                    pixel_values,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_beams=BEAM_WIDTH,
                    length_penalty=LENGTH_PENALTY,
                    early_stopping=True,
                )
            
            text = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]
            
            # Assign form field label
            if i < len(FORM_FIELD_LABELS):
                label = FORM_FIELD_LABELS[i]
            else:
                label = f"Extra Field {i - len(FORM_FIELD_LABELS) + 1}"
            
            raw_predictions.append({"label": label, "answer": text})
            
            # Draw bounding box
            draw.rectangle([x_min, y_min, x_max, y_max], outline="lime", width=3)
        
        print(f"  Stage 2 (DANCE-TrOCR): Recognized {len(raw_predictions)} fields")
        
        # Stage 3: Confidence Refiner
        refined = refine_form_predictions(raw_predictions)
        
        corrections = sum(1 for r in refined if r["corrected"])
        flags = sum(1 for r in refined if r["flag"])
        print(f"  Stage 3 (Refiner): {corrections} corrections, {flags} flagged")
        
        # Print results
        for r in refined:
            status = ""
            if r["corrected"]:
                status = f" [CORRECTED from '{r['original']}']"
            if r["flag"]:
                status += " ⚠ REVIEW"
            conf_str = f"{r['confidence']:.0%}"
            print(f"    [{r['label']:25s}] ({conf_str}) '{r['text']}'{status}")
        
        # Build output
        label_answer_pairs = [
            {
                "label": r["label"],
                "answer": r["text"],
                "confidence": round(r["confidence"], 3),
                "corrected": r["corrected"],
                "flag": r["flag"],
                "original_ocr": r["original"]
            }
            for r in refined
        ]
        
        prediction['predictions'] = sorted_boxes
        all_results[fname] = prediction
        all_label_answer[fname] = label_answer_pairs
        
        # Save annotated image
        out_img_path = os.path.join(OUTPUT_DIR, f"dance_annotated_{fname}")
        annotated_img.save(out_img_path)
        
        # Save individual JSON
        safe_name = os.path.splitext(fname)[0]
        for ch in ['<', '>', ':', '"', '/', '\\', '|', '?', '*']:
            safe_name = safe_name.replace(ch, '_')
        individual_path = os.path.join(INDIVIDUAL_DIR, f"{safe_name}.json")
        with open(individual_path, "w", encoding="utf-8") as f:
            json.dump(label_answer_pairs, f, ensure_ascii=False, indent=2)
    
    # --- Save all outputs ---
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    with open(OUTPUT_LABEL_ANSWER, "w", encoding="utf-8") as f:
        json.dump(all_label_answer, f, ensure_ascii=False, indent=2)
    
    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"DANCE-OCR Inference Complete!")
    print(f"  Images processed: {len(image_files)}")
    print(f"  Raw results:      {OUTPUT_JSON}")
    print(f"  Label-Answer:     {OUTPUT_LABEL_ANSWER}")
    print(f"  Individual JSONs: {INDIVIDUAL_DIR}")
    print(f"  Annotated images: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
