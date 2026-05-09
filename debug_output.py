import os
import pandas as pd
import torch
from datasets import Dataset, Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

df = pd.read_csv('trocr_data/labels.csv').dropna(subset=['text'])
df['image'] = 'trocr_data/crops/' + df['file_name']
df = df[df['image'].apply(os.path.exists)]

dataset = Dataset.from_pandas(df[['image', 'text']]).cast_column('image', Image()).train_test_split(seed=42, test_size=0.15)['test']

p = TrOCRProcessor.from_pretrained('E:/FFT TROCR/trocr_fftca_finetuned_hindi/checkpoint-1420')
m = VisionEncoderDecoderModel.from_pretrained('E:/FFT TROCR/trocr_fftca_finetuned_hindi/checkpoint-1420')

print('VOCAB SIZE:', len(p.tokenizer))
print('--- SAMPLES ---')
for r in dataset.select(range(10)):
    out = m.generate(p(images=r["image"], return_tensors="pt").pixel_values, max_new_tokens=64)
    text = p.batch_decode(out, skip_special_tokens=True)[0]
    print(f'REF: {r["text"]}')
    print(f'PRED: {text}')
