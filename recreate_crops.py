"""
Create NEW TrOCR training dataset from local YOLO dataset images + labels.
Generates fresh crops and a new labels.csv from scratch.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os
import csv
from PIL import Image

# --- Paths ---
YOLO_DIR = r"d:\FFT-TROCR\yolo_dataset"
CROPS_DIR = r"d:\FFT-TROCR\trocr_data\crops"
CSV_PATH = r"d:\FFT-TROCR\trocr_data\labels.csv"

# Clean start
os.makedirs(CROPS_DIR, exist_ok=True)

# --- Collect all YOLO images and labels from train/valid/test ---
all_images = []
for split in ["train", "valid", "test"]:
    img_dir = os.path.join(YOLO_DIR, split, "images")
    lbl_dir = os.path.join(YOLO_DIR, split, "labels")
    if not os.path.exists(img_dir):
        continue
    for img_file in sorted(os.listdir(img_dir)):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(img_dir, img_file)
            lbl_name = os.path.splitext(img_file)[0] + ".txt"
            lbl_path = os.path.join(lbl_dir, lbl_name)
            all_images.append((img_path, lbl_path, split))

print(f"Found {len(all_images)} YOLO images across splits")

# --- Sort bounding boxes top-to-bottom, left-to-right ---
def sort_boxes(boxes, img_h):
    """Sort boxes in reading order: top-to-bottom rows, left-to-right within rows."""
    if not boxes:
        return []
    
    boxes = sorted(boxes, key=lambda b: b[1])  # Sort by y_min
    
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
        line_sorted = sorted(line, key=lambda b: b[0])  # Sort by x_min
        sorted_boxes.extend(line_sorted)
    
    return sorted_boxes

# --- Process all images ---
labels_data = []
total_crops = 0

for img_path, lbl_path, split in all_images:
    img_basename = os.path.splitext(os.path.basename(img_path))[0]
    
    try:
        img = Image.open(img_path).convert("RGB")
        img_w, img_h = img.size
    except Exception as e:
        print(f"  ERROR opening {img_path}: {e}")
        continue
    
    # Read YOLO labels
    boxes = []
    if os.path.exists(lbl_path):
        with open(lbl_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    x_c, y_c, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    x_min = int((x_c - w/2) * img_w)
                    y_min = int((y_c - h/2) * img_h)
                    x_max = int((x_c + w/2) * img_w)
                    y_max = int((y_c + h/2) * img_h)
                    x_min, y_min = max(0, x_min), max(0, y_min)
                    x_max, y_max = min(img_w, x_max), min(img_h, y_max)
                    boxes.append((x_min, y_min, x_max, y_max))
    
    if not boxes:
        print(f"  No labels for {img_basename}")
        continue
    
    # Sort in reading order
    sorted_bboxes = sort_boxes(boxes, img_h)
    
    print(f"  {img_basename}: {len(sorted_bboxes)} text regions ({split})")
    
    # Crop and save
    for idx, (x_min, y_min, x_max, y_max) in enumerate(sorted_bboxes):
        # Add small padding
        padding = 5
        x_min_p = max(0, x_min - padding)
        y_min_p = max(0, y_min - padding)
        x_max_p = min(img_w, x_max + padding)
        y_max_p = min(img_h, y_max + padding)
        
        crop = img.crop((x_min_p, y_min_p, x_max_p, y_max_p))
        
        # Skip tiny crops
        if crop.width < 10 or crop.height < 5:
            continue
        
        crop_filename = f"{img_basename}_crop_{idx}.jpg"
        crop_path = os.path.join(CROPS_DIR, crop_filename)
        crop.save(crop_path, quality=95)
        
        labels_data.append({
            "file_name": crop_filename,
            "text": "",  # Will be auto-labeled next
            "split": split
        })
        total_crops += 1

# --- Save new labels.csv ---
with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=["file_name", "text"])
    writer.writeheader()
    for row in labels_data:
        writer.writerow({"file_name": row["file_name"], "text": row["text"]})

print(f"\n{'='*60}")
print(f"DONE!")
print(f"  Total crops created: {total_crops}")
print(f"  From {len(all_images)} form images")
print(f"  Saved to: {CROPS_DIR}")
print(f"  Labels CSV: {CSV_PATH} (text column is EMPTY - needs labeling)")
print(f"\nNext step: Run auto-labeling to fill in text labels.")
