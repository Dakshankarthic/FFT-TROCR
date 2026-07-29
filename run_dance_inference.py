import os
import random
import torch
import pandas as pd
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_DIR = "./dance_trocr_finetuned/final"
CSV_PATH = "./trocr_data/labels.csv"
IMAGES_DIR = "./trocr_data/crops"

def main():
    print("="*60)
    print("DANCE-TrOCR Inference Tester")
    print("="*60)

    if not os.path.exists(MODEL_DIR):
        print(f"\n[ERROR] Model not found at: {MODEL_DIR}")
        print("Please download the 'dance_trocr_finetuned.zip' from Kaggle and extract it so the 'final' folder is inside 'dance_trocr_finetuned' in this directory.")
        return

    print("\n1. Loading DANCE-TrOCR model into memory...")
    processor = TrOCRProcessor.from_pretrained(MODEL_DIR)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print("2. Loading dataset...")
    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=['text'])
    df = df[df['text'].str.strip() != '']
    
    # Pick 5 random images to test
    sample_df = df.sample(n=min(5, len(df)), random_state=random.randint(0, 10000))

    print("\n3. Running Predictions (using Beam Search)...\n")
    
    for idx, row in sample_df.iterrows():
        img_path = os.path.join(IMAGES_DIR, row['file_name'])
        true_label = row['text']

        if not os.path.exists(img_path):
            continue

        image = Image.open(img_path).convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

        # The DANCE methodology utilizes Beam Search (width=5) for inference
        with torch.no_grad():
            generated_ids = model.generate(
                pixel_values,
                max_new_tokens=64,
                num_beams=5,
                early_stopping=True
            )

        predicted_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        print("-" * 50)
        print(f"File:     {row['file_name']}")
        print(f"Ground Truth: {true_label}")
        print(f"PREDICTED:    {predicted_text}")
        
        # Simple visual check
        if true_label.strip() == predicted_text.strip():
            print("Status:   ✅ PERFECT MATCH")
        else:
            print("Status:   ❌ MISMATCH (or slight spelling difference)")

    print("-" * 50)
    print("\nInference complete!")

if __name__ == "__main__":
    main()
