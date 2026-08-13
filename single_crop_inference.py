import os
import sys
import torch
import pandas as pd
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

TROCR_MODEL_DIR = "./dance_trocr_finetuned/final"
CSV_PATH = "./trocr_data/labels.csv"

def main():
    if len(sys.argv) < 2:
        print("Usage: python single_crop_inference.py <image_path>")
        sys.exit(1)
        
    IMAGE_PATH = sys.argv[1]
    if not os.path.exists(IMAGE_PATH):
        print(f"File not found: {IMAGE_PATH}")
        sys.exit(1)

    print("="*60)
    print(f"DANCE-TrOCR Single Crop Inference")
    print(f"Testing: {os.path.basename(IMAGE_PATH)}")
    print("="*60)

    print("\n1. Loading base processor and rebuilding tokenizer...")
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
    
    df_all = pd.read_csv(CSV_PATH)
    df_all = df_all.dropna(subset=['text'])
    df_all['text'] = df_all['text'].astype(str)
    df_all = df_all[df_all['text'].str.strip() != '']
    
    unique_chars = set()
    for text in df_all['text'].tolist():
        for char in text:
            unique_chars.add(char)
            
    new_tokens = sorted(list(unique_chars))
    processor.tokenizer.add_tokens(new_tokens)
    
    print("2. Loading fine-tuned model weights...")
    model = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print("3. Generating prediction (Beam Search)...\n")
    img = Image.open(IMAGE_PATH).convert("RGB")
    pixel_values = processor(images=img, return_tensors="pt").pixel_values.to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=64,
            num_beams=5,
            early_stopping=True
        )

    predicted_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    print("-" * 50)
    print(f"PREDICTED TEXT: {predicted_text}")
    print("-" * 50)

if __name__ == "__main__":
    main()
