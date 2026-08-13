import os
import glob
from PIL import Image, ImageDraw
import pandas as pd
from roboflow import Roboflow
import openpyxl
from openpyxl.drawing.image import Image as OpenpyxlImage
import sys
import io

# Ensure UTF-8 output encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Paths
INPUT_DIR = r"d:\FFT-TROCR\Hindi HA data"
CROPS_DIR = r"d:\FFT-TROCR\Hindi_HA_crops"
ANNOTATED_DIR = r"d:\FFT-TROCR\Hindi_HA_annotated"
EXCEL_PATH = r"d:\FFT-TROCR\hindi_annotation.xlsx"

# Roboflow Config (same as dance_inference.py)
ROBOFLOW_WORKSPACE = "dk-nyqaq"
ROBOFLOW_API_KEY = "tZCHxWadc7wqitnu6MlT"
PROJECT_NAME = "ocr-ayc9e"
MODEL_VERSION = 2

# YOLOv11 Tuning Parameters
CONFIDENCE_THRESHOLD = 30  # Increase to reduce false detections (default: 15)
OVERLAP_THRESHOLD = 30     # Decrease to reduce duplicate/overlapping boxes (default: 40)
CROP_PADDING = 12          # Increase if text is being cut off at the edges (default: 10)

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

def main():
    os.makedirs(CROPS_DIR, exist_ok=True)
    os.makedirs(ANNOTATED_DIR, exist_ok=True)
    
    # Get all input images
    image_paths = sorted(glob.glob(os.path.join(INPUT_DIR, "*.jpg")))
    print(f"Found {len(image_paths)} images in {INPUT_DIR} to process...")

    if not image_paths:
        print("No images found. Exiting.")
        return

    # Connect to Roboflow
    print("Connecting to Roboflow YOLOv11 model...")
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(PROJECT_NAME)
    yolo_model = project.version(MODEL_VERSION).model

    # Excel Setup
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Hindi Annotation"
    
    # Set headers
    ws.append(["Serial / Crop ID", "Hindi Transcription (Human Input)", "Cropped Image"])
    
    # Style the headers
    ws.column_dimensions['A'].width = 30
    ws.column_dimensions['B'].width = 40
    ws.column_dimensions['C'].width = 45
    
    row_idx = 2  # Start writing from row 2 (row 1 is header)
    total_crops = 0

    for img_path in image_paths:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"\nProcessing {base_name}...")
        
        try:
            # Predict bounding boxes
            prediction = yolo_model.predict(img_path, confidence=CONFIDENCE_THRESHOLD, overlap=OVERLAP_THRESHOLD).json()
            predictions = prediction.get('predictions', [])
            
            # Sort boxes in reading order
            sorted_boxes = sort_bounding_boxes(predictions)
            print(f"  Detected {len(sorted_boxes)} text regions.")
            
            original_img = Image.open(img_path).convert("RGB")
            annotated_img = original_img.copy()
            draw = ImageDraw.Draw(annotated_img)
            
            for idx, box in enumerate(sorted_boxes):
                # Padding around crops
                padding = CROP_PADDING
                x_min = max(0, int(box['x_min']) - padding)
                y_min = max(0, int(box['y_min']) - padding)
                x_max = min(original_img.width, int(box['x_max']) + padding)
                y_max = min(original_img.height, int(box['y_max']) + padding)
                
                # Crop and save image
                crop_img = original_img.crop((x_min, y_min, x_max, y_max))
                crop_filename = f"{base_name}_crop_{idx+1}.jpg"
                crop_path = os.path.join(CROPS_DIR, crop_filename)
                crop_img.save(crop_path)
                
                # Draw bounding box and index on full image
                draw.rectangle([x_min, y_min, x_max, y_max], outline="lime", width=3)
                # Simple backdrop for text so it stands out
                draw.rectangle([x_min, y_min - 15, x_min + 30, y_min], fill="lime")
                draw.text((x_min + 2, y_min - 14), str(total_crops + 1), fill="black")
                
                # Write to Excel row
                crop_id = f"{total_crops + 1} ({crop_filename})"
                ws.cell(row=row_idx, column=1, value=crop_id) # Column A: Crop ID / Serial
                ws.cell(row=row_idx, column=2, value="")      # Column B: Empty for user transcription
                
                # Load image for Excel
                xl_img = OpenpyxlImage(crop_path)
                
                # Set dynamic size to fit cell comfortably
                max_height = 80
                if xl_img.height > max_height:
                    scale = max_height / xl_img.height
                    xl_img.width = int(xl_img.width * scale)
                    xl_img.height = max_height
                
                # Set row height based on image height (with a little padding)
                ws.row_dimensions[row_idx].height = max_height + 10
                
                # Add image to Column C
                ws.add_image(xl_img, f"C{row_idx}")
                
                row_idx += 1
                total_crops += 1
            
            # Save annotated image
            annotated_path = os.path.join(ANNOTATED_DIR, f"annotated_{base_name}.jpg")
            annotated_img.save(annotated_path)
                 
        except Exception as e:
            print(f"  Error processing {base_name}: {e}")

    # Save Workbook
    try:
        wb.save(EXCEL_PATH)
        print(f"\nExcel file saved to: {EXCEL_PATH}")
    except PermissionError:
        import random
        alt_path = EXCEL_PATH.replace(".xlsx", f"_{random.randint(1000, 9999)}.xlsx")
        print(f"\n[WARNING] Permission denied. Could not write to '{EXCEL_PATH}' (is it open in Excel?).")
        print(f"Saving to alternative path: '{alt_path}' instead.")
        wb.save(alt_path)
    print(f"Total crops generated: {total_crops}")

if __name__ == "__main__":
    main()
