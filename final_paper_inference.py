import os
import json
import torch
from PIL import Image, ImageDraw
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from roboflow import Roboflow

ROBOFLOW_WORKSPACE = "dk-nyqaq"
ROBOFLOW_API_KEY = "tZCHxWadc7wqitnu6MlT"
PROJECT_NAME = "text-nec7t"
MODEL_VERSION = 1

IMAGE_FOLDER = r"C:\Users\daksh\Downloads\deo"
OUTPUT_JSON = r"E:\FFT TROCR\final_paper_results.json"
MODEL_PATH = r"E:\FFT TROCR\trocr_fftca_finetuned_hindi\checkpoint-1420"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print(f"Loading custom fine-tuned TrOCR model from: {MODEL_PATH}")

processor = TrOCRProcessor.from_pretrained(MODEL_PATH)

model = VisionEncoderDecoderModel.from_pretrained(MODEL_PATH).to(device)
print("FFTCA Neural pathways successfully configured and loaded.")

print("Connecting to Custom Roboflow YOLOv11 Model (text-nec7t)...")
rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace(ROBOFLOW_WORKSPACE).project(PROJECT_NAME)
yolo_model = project.version(MODEL_VERSION).model

def sort_bounding_boxes(boxes):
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

image_files = [f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
image_files.sort()

# ── Form field labels (top-to-bottom order on the form) ─────────────────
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

OUTPUT_LABEL_ANSWER = os.path.join(os.path.dirname(OUTPUT_JSON), "label_answer_results.json")
INDIVIDUAL_DIR = os.path.join(os.path.dirname(OUTPUT_JSON), "individual_results")
os.makedirs(INDIVIDUAL_DIR, exist_ok=True)

all_results = {}
all_label_answer = {}

for idx, fname in enumerate(image_files, 1):
    image_path = os.path.join(IMAGE_FOLDER, fname)
    print(f"\n=======================================================")
    print(f"[{idx}/{len(image_files)}] Processing: {fname}")
    
    prediction = yolo_model.predict(image_path, confidence=50, overlap=30).json()
    predictions = prediction.get('predictions', [])
    print(f"  -> Detected {len(predictions)} handwritten regions.")
    
    sorted_boxes = sort_bounding_boxes(predictions)
    
    original_img = Image.open(image_path).convert("RGB")
    annotated_img = original_img.copy()
    draw = ImageDraw.Draw(annotated_img)

    label_answer_pairs = []

    for i, box in enumerate(sorted_boxes):
        padding = 15
        x_min = max(0, int(box['x_min']) - padding)
        y_min = max(0, int(box['y_min']) - padding)
        x_max = min(original_img.width, int(box['x_max']) + padding)
        y_max = min(original_img.height, int(box['y_max']) + padding)
        
        crop_img = original_img.crop((x_min, y_min, x_max, y_max))
        
        pixel_values = processor(images=crop_img, return_tensors="pt").pixel_values.to(device)
        generated_ids = model.generate(pixel_values, max_new_tokens=64)
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        box['fftca_text'] = text

        # Assign form field label by position order
        if i < len(FORM_FIELD_LABELS):
            label = FORM_FIELD_LABELS[i]
        else:
            label = f"Extra Field {i - len(FORM_FIELD_LABELS) + 1}"

        label_answer_pairs.append({"label": label, "answer": text})
        print(f"     [{label}] '{text}'")
        
        draw.rectangle([x_min, y_min, x_max, y_max], outline="red", width=3)

    prediction['predictions'] = sorted_boxes
    all_results[fname] = prediction
    all_label_answer[fname] = label_answer_pairs

    # Save annotated image
    out_img_path = os.path.join(r"E:\FFT TROCR", f"final_annotated_{fname}")
    annotated_img.save(out_img_path)

    # Save individual label-answer JSON per image
    safe_name = os.path.splitext(fname)[0]
    for ch in ['<', '>', ':', '"', '/', '\\', '|', '?', '*']:
        safe_name = safe_name.replace(ch, '_')
    individual_path = os.path.join(INDIVIDUAL_DIR, f"{safe_name}.json")
    with open(individual_path, "w", encoding="utf-8") as f:
        json.dump(label_answer_pairs, f, ensure_ascii=False, indent=2)

# ── Save all outputs ────────────────────────────────────────────────────

# 1. Raw results (full bounding box data)
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)

# 2. Combined label-answer JSON (clean, label + answer only)
with open(OUTPUT_LABEL_ANSWER, "w", encoding="utf-8") as f:
    json.dump(all_label_answer, f, ensure_ascii=False, indent=2)

print(f"\nDone!")
print(f"  Raw results      : {OUTPUT_JSON}")
print(f"  Label-Answer JSON : {OUTPUT_LABEL_ANSWER}")
print(f"  Individual JSONs  : {INDIVIDUAL_DIR}")
