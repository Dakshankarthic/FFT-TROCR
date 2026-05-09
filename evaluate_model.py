import os
import torch
import pandas as pd
from datasets import Dataset, Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import evaluate
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv("trocr_data/labels.csv").dropna(subset=['text'])
df['text'] = df['text'].astype(str)
df['image'] = "trocr_data/crops/" + df['file_name']
df = df[df['image'].apply(os.path.exists)]

dataset = Dataset.from_pandas(df[['image', 'text']]).cast_column("image", Image())
dataset = dataset.train_test_split(test_size=0.15, seed=42)["test"]

model_path = r"E:\FFT TROCR\trocr_fftca_finetuned_hindi\checkpoint-1420"
processor = TrOCRProcessor.from_pretrained(model_path)
model = VisionEncoderDecoderModel.from_pretrained(model_path).to(device)
cer_metric = evaluate.load("cer")
wer_metric = evaluate.load("wer")

print(f"Evaluating {len(dataset)} validation samples...")
preds, refs = [], []
model.eval()

for item in tqdm(dataset):
    pixel_values = processor(images=item["image"], return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        generated_ids = model.generate(pixel_values, max_new_tokens=64)
    pred_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    preds.append(pred_text)
    refs.append(item["text"])

cer = cer_metric.compute(predictions=preds, references=refs)
wer = wer_metric.compute(predictions=preds, references=refs)

print(f"\nRESULTS:")
print(f"CER: {cer*100:.2f}%")
print(f"WER: {wer*100:.2f}%")
print(f"CRR: {(1 - cer)*100:.2f}%")
print(f"WRR: {(1 - wer)*100:.2f}%")
