import os
import random
import numpy as np
import torch
import pandas as pd
from PIL import Image, ImageFilter, ImageEnhance
from datasets import Dataset, Image as HFImage
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, Seq2SeqTrainer, Seq2SeqTrainingArguments, default_data_collator

def augment_image(pil_image):
    pil_image = pil_image.convert("RGB")

    if random.random() > 0.3:
        angle = random.uniform(-8, 8)
        pil_image = pil_image.rotate(angle, expand=True, fillcolor=(255, 255, 255))

    if random.random() > 0.3:
        pil_image = ImageEnhance.Brightness(pil_image).enhance(random.uniform(0.5, 1.5))

    if random.random() > 0.3:
        pil_image = ImageEnhance.Contrast(pil_image).enhance(random.uniform(0.5, 1.5))

    if random.random() > 0.4:
        pil_image = ImageEnhance.Sharpness(pil_image).enhance(random.uniform(0.3, 2.0))

    if random.random() > 0.6:
        pil_image = pil_image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))

    if random.random() > 0.6:
        arr = np.array(pil_image).astype(int)
        arr += np.random.randint(-20, 20, arr.shape)
        pil_image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    return pil_image

def load_data(csv_path, image_dir):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['text'])

    if len(df) == 0:
        return [], []

    df['text'] = df['text'].astype(str)
    df['image'] = image_dir + '/' + df['file_name']
    mask = df['image'].apply(os.path.exists)
    df = df[mask]

    if len(df) == 0:
        return [], []

    dataset = Dataset.from_pandas(df[['image', 'text']])
    dataset = dataset.cast_column("image", HFImage())
    return dataset, df['text'].tolist()

dataset_path = "./trocr_data/labels.csv"
images_path = "./trocr_data/crops"

print("Loading dataset...")
my_dataset, all_texts = load_data(dataset_path, images_path)

if len(my_dataset) == 0:
    print("ERROR: No labeled data found in labels.csv!")
    exit()

dataset_dict = my_dataset.train_test_split(test_size=0.15, seed=42)
train_dataset = dataset_dict["train"]
eval_dataset = dataset_dict["test"]

BASE_MODEL = "microsoft/trocr-large-handwritten"
print(f"Loading {BASE_MODEL}...")
processor = TrOCRProcessor.from_pretrained(BASE_MODEL)
model = VisionEncoderDecoderModel.from_pretrained(BASE_MODEL)

print("Extracting unique characters from dataset...")
unique_chars = set()
for text in all_texts:
    for char in text:
        unique_chars.add(char)

new_tokens = sorted(list(unique_chars))
num_added_toks = processor.tokenizer.add_tokens(new_tokens)
print(f"Added {num_added_toks} new tokens to the vocabulary.")

model.decoder.resize_token_embeddings(len(processor.tokenizer))
model.config.decoder.vocab_size = len(processor.tokenizer)
model.config.vocab_size = len(processor.tokenizer)

print("Applying FFTCA methodology (Freezing layers)...")

for param in model.encoder.parameters():
    param.requires_grad = False

decoder_layers = model.decoder.model.decoder.layers
num_layers = len(decoder_layers)
print(f"Decoder has {num_layers} layers total.")

freeze_up_to = num_layers // 2
for i in range(freeze_up_to):
    for param in decoder_layers[i].parameters():
        param.requires_grad = False

for i in range(freeze_up_to, num_layers):
    for param in decoder_layers[i].parameters():
        param.requires_grad = True

for param in model.decoder.output_projection.parameters():
    param.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id

def preprocess_train(examples):
    images = [augment_image(img) for img in examples["image"]]
    pixel_values = processor(images=images, return_tensors="pt").pixel_values
    labels = processor.tokenizer(
        text=examples["text"],
        padding="max_length",
        max_length=64,
        truncation=True
    ).input_ids
    labels = [[-100 if token == processor.tokenizer.pad_token_id else token for token in seq] for seq in labels]
    examples["pixel_values"] = pixel_values
    examples["labels"] = labels
    return examples

def preprocess_eval(examples):
    pixel_values = processor(images=examples["image"], return_tensors="pt").pixel_values
    labels = processor.tokenizer(
        text=examples["text"],
        padding="max_length",
        max_length=64,
        truncation=True
    ).input_ids
    labels = [[-100 if token == processor.tokenizer.pad_token_id else token for token in seq] for seq in labels]
    examples["pixel_values"] = pixel_values
    examples["labels"] = labels
    return examples

print("Preprocessing dataset (augmentation applied to training only)...")
train_dataset = train_dataset.map(preprocess_train, batched=True, remove_columns=["image", "text"])
eval_dataset = eval_dataset.map(preprocess_eval, batched=True, remove_columns=["image", "text"])

import evaluate
cer_metric = evaluate.load("cer")
wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    labels_ids = pred.label_ids
    pred_ids = pred.predictions

    vocab_size = len(processor.tokenizer)
    pred_ids = np.clip(pred_ids, 0, vocab_size - 1)

    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id
    label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)

    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"cer": cer, "wer": wer}

training_args = Seq2SeqTrainingArguments(
    output_dir="./trocr_fftca_finetuned_hindi",
    predict_with_generate=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    fp16=torch.cuda.is_available(),
    num_train_epochs=70,
    logging_steps=10,
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_steps=100,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="cer",
    greater_is_better=False,
)

print("Setting up trainer...")
trainer = Seq2SeqTrainer(
    model=model,
    processing_class=processor,
    args=training_args,
    compute_metrics=compute_metrics,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=default_data_collator,
)

print("Starting HINDI FFTCA Large Training with Data Augmentation!")
trainer.train()

model.save_pretrained("./trocr_fftca_finetuned_hindi/final")
processor.save_pretrained("./trocr_fftca_finetuned_hindi/final")

print("Training complete! Model saved to ./trocr_fftca_finetuned_hindi/final")
