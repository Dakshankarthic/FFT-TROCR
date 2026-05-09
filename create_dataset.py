import os
import glob
from PIL import Image
import pandas as pd
from roboflow import Roboflow

RAW_IMAGES_DIR = r"C:\Users\daksh\Downloads\drive-download-20260328T163440Z-3-001"

DATASET_DIR = "trocr_data"
CROPS_DIR = os.path.join(DATASET_DIR, "crops")
CSV_PATH = os.path.join(DATASET_DIR, "labels.csv")

ROBOFLOW_WORKSPACE = "dk-nyqaq"
ROBOFLOW_API_KEY = "tZCHxWadc7wqitnu6MlT"
PROJECT_NAME = "ocr-ayc9e"
MODEL_VERSION = 2

os.makedirs(CROPS_DIR, exist_ok=True)

print("Connecting to Roboflow YOLO model...")
rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace(ROBOFLOW_WORKSPACE).project(PROJECT_NAME)
yolo_model = project.version(MODEL_VERSION).model

image_paths = glob.glob(os.path.join(RAW_IMAGES_DIR, "*.jpg"))
print(f"Found {len(image_paths)} images to process...")

labels_data = []
total_crops = 0

for image_path in image_paths:
    print(f"Processing: {os.path.basename(image_path)}")
    try:
        prediction = yolo_model.predict(image_path, confidence=15, overlap=40).json()
        predictions = prediction.get('predictions', [])
        
        original_img = Image.open(image_path).convert("RGB")
        
        for idx, box in enumerate(predictions):
            x_min = int(box['x'] - (box['width'] / 2))
            y_min = int(box['y'] - (box['height'] / 2))
            x_max = int(box['x'] + (box['width'] / 2))
            y_max = int(box['y'] + (box['height'] / 2))
            
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(original_img.width, x_max), min(original_img.height, y_max)
            
            crop_img = original_img.crop((x_min, y_min, x_max, y_max))
            
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            crop_filename = f"{base_name}_crop_{idx}.jpg"
            crop_path = os.path.join(CROPS_DIR, crop_filename)
            crop_img.save(crop_path)
            
            labels_data.append({
                "file_name": crop_filename,
                "text": ""  
            })
            total_crops += 1
            
    except Exception as e:
        print(f"Failed to process {image_path}: {e}")

df = pd.DataFrame(labels_data)
if not os.path.exists(CSV_PATH) or len(labels_data) > 0:
    df.to_csv(CSV_PATH, index=False)
    print(f"\n--- SUCCESS ---")
    print(f"Generated {total_crops} cropped images in: {CROPS_DIR}")
    print(f"Created annotation template at: {CSV_PATH}")
    print("\nNEXT STEPS:")
    print(f"1. Open {CSV_PATH} in Excel or Notepad.")
    print(f"2. Look at each cropped image in the {CROPS_DIR} folder.")
    print("3. Type the actual hand-written text for that image into the 'text' column of the CSV.")
    print("4. Save the CSV.")
    print("5. Run train_trocr.py to start your FFT fine-tuning process.")
else:
    print("\nNo crops were generated.")
