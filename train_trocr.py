import torch
import pandas as pd
from datasets import Dataset, Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, Seq2SeqTrainer, Seq2SeqTrainingArguments, default_data_collator

def load_data(csv_path, image_dir):
    df = pd.read_csv(csv_path)
    df['image'] = image_dir + '/' + df['file_name']
    dataset = Dataset.from_pandas(df[['image', 'text']])
    dataset = dataset.cast_column("image", Image()) 
    return dataset

dataset_path = "./trocr_data/labels.csv"
images_path = "./trocr_data/crops"

my_dataset = load_data(dataset_path, images_path)
dataset_dict = my_dataset.train_test_split(test_size=0.15)
train_dataset = dataset_dict["train"]
eval_dataset = dataset_dict["test"]

print("Loading Model and Processor...")
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

print("Freezing layers as per FFTCA methodology...")

for param in model.encoder.parameters():
    param.requires_grad = False

decoder_layers = model.decoder.model.decoder.layers
num_layers = len(decoder_layers)

for i in range(10):
    for param in decoder_layers[i].parameters():
        param.requires_grad = False

for i in range(10, num_layers): 
    for param in decoder_layers[i].parameters():
        param.requires_grad = True

for param in model.decoder.output_projection.parameters():
    param.requires_grad = True

model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.vocab_size = model.config.decoder.vocab_size

def preprocess_dataset(examples):
    pixel_values = processor(images=examples["image"], return_tensors="pt").pixel_values
    labels = processor.tokenizer(
        text=examples["text"], 
        padding="max_length", 
        max_length=64,
        truncation=True
    ).input_ids
    labels = [label if label != processor.tokenizer.pad_token_id else -100 for label in labels]
    examples["pixel_values"] = pixel_values
    examples["labels"] = labels
    return examples

train_dataset = train_dataset.map(preprocess_dataset, batched=True, remove_columns=["image", "text"])
eval_dataset = eval_dataset.map(preprocess_dataset, batched=True, remove_columns=["image", "text"])

import evaluate
cer_metric = evaluate.load("cer")
wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    labels_ids = pred.label_ids
    pred_ids = pred.predictions

    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id
    label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)

    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"cer": cer, "wer": wer}

training_args = Seq2SeqTrainingArguments(
    output_dir="./trocr_fftca_finetuned",
    predict_with_generate=True,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    fp16=True,
    num_train_epochs=20,
    logging_steps=10,
    learning_rate=5e-5,
    save_total_limit=1,
)

print("Setting up trainer...")
trainer = Seq2SeqTrainer(
    model=model,
    tokenizer=processor.feature_extractor,
    args=training_args,
    compute_metrics=compute_metrics,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=default_data_collator,
)

print("Starting training...")
trainer.train()
trainer.save_model("./trocr_fftca_finetuned/final")
print("Training complete! Model saved to ./trocr_fftca_finetuned/final")
