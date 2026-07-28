"""
DANCE-TrOCR: Dual Attention Network with Character-level Enhanced OCR
Novel Training Script for Bilingual (English + Hindi) Handwritten Text Recognition

Key innovations over FFTCA-TrOCR:
1. Selective unfreezing of BOTH encoder (last 4) AND decoder (last 4) layers
2. Character-level tokenizer with Hindi token expansion
3. Heavy data augmentation (rotation, blur, noise, elastic distortion, perspective)
4. Cosine annealing with warm restarts
5. Label smoothing (0.1) to reduce overconfidence
6. Beam search decoding during evaluation
7. Kaggle-optimized (batch_size=4, grad_accum=4 for T4/P100)

Usage:
    python train_dance_trocr.py
"""

import os
import random
import numpy as np
import torch
import pandas as pd
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
from datasets import Dataset, Image as HFImage
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
    EarlyStoppingCallback,
)
import evaluate

# ═══════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════
BASE_MODEL = "microsoft/trocr-large-handwritten"
DATASET_CSV = "./trocr_data/labels.csv"
IMAGES_DIR = "./trocr_data/crops"
OUTPUT_DIR = "./dance_trocr_finetuned"

# Training hyperparameters (Kaggle T4/P100 optimized)
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4        # Effective batch size = 16
NUM_EPOCHS = 50
LEARNING_RATE = 2e-5
WARMUP_STEPS = 150
MAX_SEQ_LENGTH = 64
LABEL_SMOOTHING = 0.1
TEST_SPLIT = 0.15
SEED = 42

# DANCE-specific: Layer unfreezing config
ENCODER_UNFREEZE_LAST_N = 4   # Unfreeze last 4 encoder layers
DECODER_UNFREEZE_LAST_N = 4   # Unfreeze last 4 decoder layers

# ═══════════════════════════════════════════════════════════════
# Reproducibility
# ═══════════════════════════════════════════════════════════════
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ═══════════════════════════════════════════════════════════════
# Data Augmentation — Heavy augmentation for small datasets
# ═══════════════════════════════════════════════════════════════
def elastic_distortion(pil_image, alpha=15, sigma=3):
    """Apply elastic distortion to simulate handwriting variation."""
    arr = np.array(pil_image)
    h, w = arr.shape[:2]
    
    dx = np.random.uniform(-1, 1, (h, w)).astype(np.float32) * alpha
    dy = np.random.uniform(-1, 1, (h, w)).astype(np.float32) * alpha
    
    # Smooth displacement fields
    from scipy.ndimage import gaussian_filter
    dx = gaussian_filter(dx, sigma)
    dy = gaussian_filter(dy, sigma)
    
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = np.clip(x + dx, 0, w - 1).astype(np.float32)
    map_y = np.clip(y + dy, 0, h - 1).astype(np.float32)
    
    import cv2
    distorted = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR, 
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return Image.fromarray(distorted)


def perspective_transform(pil_image, max_warp=0.05):
    """Apply random perspective transform."""
    w, h = pil_image.size
    
    # Random corners displacement
    tl = (random.uniform(0, max_warp * w), random.uniform(0, max_warp * h))
    tr = (w - random.uniform(0, max_warp * w), random.uniform(0, max_warp * h))
    br = (w - random.uniform(0, max_warp * w), h - random.uniform(0, max_warp * h))
    bl = (random.uniform(0, max_warp * w), h - random.uniform(0, max_warp * h))
    
    coeffs = _find_coeffs(
        [(0, 0), (w, 0), (w, h), (0, h)],
        [tl, tr, br, bl]
    )
    return pil_image.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC,
                                fillcolor=(255, 255, 255))


def _find_coeffs(source_coords, target_coords):
    """Calculate perspective transform coefficients."""
    matrix = []
    for s, t in zip(source_coords, target_coords):
        matrix.append([t[0], t[1], 1, 0, 0, 0, -s[0]*t[0], -s[0]*t[1]])
        matrix.append([0, 0, 0, t[0], t[1], 1, -s[1]*t[0], -s[1]*t[1]])
    A = np.matrix(matrix, dtype=np.float64)
    B = np.array([s for p in source_coords for s in p]).reshape(8)
    res = np.dot(np.linalg.inv(A.T * A) * A.T, B)
    return np.array(res).reshape(8).tolist()


def augment_image_heavy(pil_image):
    """
    DANCE augmentation pipeline — much heavier than FFTCA-TrOCR.
    Simulates real-world handwriting variability with a small dataset.
    """
    pil_image = pil_image.convert("RGB")
    
    # 1. Rotation (±15° — wider than FFTCA's ±8°)
    if random.random() > 0.25:
        angle = random.uniform(-15, 15)
        pil_image = pil_image.rotate(angle, expand=True, fillcolor=(255, 255, 255))
    
    # 2. Perspective transform (simulates camera angle variation)
    if random.random() > 0.5:
        pil_image = perspective_transform(pil_image, max_warp=0.04)
    
    # 3. Elastic distortion (simulates handwriting warping)
    if random.random() > 0.6:
        try:
            pil_image = elastic_distortion(pil_image, alpha=12, sigma=3)
        except ImportError:
            pass  # Skip if scipy/cv2 not available
    
    # 4. Brightness jitter
    if random.random() > 0.3:
        factor = random.uniform(0.5, 1.5)
        pil_image = ImageEnhance.Brightness(pil_image).enhance(factor)
    
    # 5. Contrast jitter
    if random.random() > 0.3:
        factor = random.uniform(0.5, 1.5)
        pil_image = ImageEnhance.Contrast(pil_image).enhance(factor)
    
    # 6. Sharpness jitter
    if random.random() > 0.4:
        factor = random.uniform(0.3, 2.5)
        pil_image = ImageEnhance.Sharpness(pil_image).enhance(factor)
    
    # 7. Gaussian blur (simulates focus issues)
    if random.random() > 0.6:
        radius = random.uniform(0.3, 1.5)
        pil_image = pil_image.filter(ImageFilter.GaussianBlur(radius=radius))
    
    # 8. Random noise injection
    if random.random() > 0.6:
        arr = np.array(pil_image).astype(np.int16)
        noise = np.random.randint(-25, 25, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        pil_image = Image.fromarray(arr)
    
    # 9. Random erasing (small patches to simulate ink smudges)
    if random.random() > 0.7:
        arr = np.array(pil_image)
        h, w = arr.shape[:2]
        eh = random.randint(2, max(3, h // 6))
        ew = random.randint(2, max(3, w // 6))
        ey = random.randint(0, max(0, h - eh))
        ex = random.randint(0, max(0, w - ew))
        arr[ey:ey+eh, ex:ex+ew] = random.choice([0, 255])  # Black or white patch
        pil_image = Image.fromarray(arr)
    
    # 10. Color inversion (rare — simulates negative scanning)
    if random.random() > 0.95:
        pil_image = ImageOps.invert(pil_image)
    
    return pil_image


# ═══════════════════════════════════════════════════════════════
# Dataset Loading
# ═══════════════════════════════════════════════════════════════
def load_data(csv_path, image_dir):
    """Load dataset from CSV, filtering out empty/missing entries."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['text'])
    df['text'] = df['text'].astype(str)
    df = df[df['text'].str.strip() != '']
    
    df['image'] = image_dir + '/' + df['file_name']
    mask = df['image'].apply(os.path.exists)
    df = df[mask]
    
    if len(df) == 0:
        raise ValueError(f"No valid data found in {csv_path}!")
    
    print(f"Loaded {len(df)} labeled samples")
    
    dataset = Dataset.from_pandas(df[['image', 'text']].reset_index(drop=True))
    dataset = dataset.cast_column("image", HFImage())
    return dataset, df['text'].tolist()


print("=" * 60)
print("DANCE-TrOCR Training")
print("Dual Attention Network with Character-level Enhanced OCR")
print("=" * 60)

# Load data
print("\n[1/6] Loading dataset...")
my_dataset, all_texts = load_data(DATASET_CSV, IMAGES_DIR)
dataset_dict = my_dataset.train_test_split(test_size=TEST_SPLIT, seed=SEED)
train_dataset = dataset_dict["train"]
eval_dataset = dataset_dict["test"]
print(f"  Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")

# ═══════════════════════════════════════════════════════════════
# Model & Tokenizer Setup
# ═══════════════════════════════════════════════════════════════
print(f"\n[2/6] Loading base model: {BASE_MODEL}...")
processor = TrOCRProcessor.from_pretrained(BASE_MODEL)
model = VisionEncoderDecoderModel.from_pretrained(BASE_MODEL)

# --- Character-level tokenizer expansion (English + Hindi) ---
print("\n[3/6] Expanding tokenizer with dataset characters (Hindi + English)...")
unique_chars = set()
for text in all_texts:
    for char in text:
        unique_chars.add(char)

# Add all unique characters as individual tokens
new_tokens = sorted(list(unique_chars))
num_added = processor.tokenizer.add_tokens(new_tokens)
print(f"  Added {num_added} new character tokens to vocabulary")
print(f"  Total vocab size: {len(processor.tokenizer)}")

# Resize decoder embeddings to match new vocab
model.decoder.resize_token_embeddings(len(processor.tokenizer))
model.config.decoder.vocab_size = len(processor.tokenizer)
model.config.vocab_size = len(processor.tokenizer)

# ═══════════════════════════════════════════════════════════════
# DANCE Dual Attention Freezing Strategy
# ═══════════════════════════════════════════════════════════════
print(f"\n[4/6] Applying DANCE freezing strategy...")
print(f"  Innovation: Unfreezing BOTH encoder AND decoder layers")

# --- Encoder: Freeze all EXCEPT last N layers ---
encoder_layers = model.encoder.encoder.layer
num_encoder_layers = len(encoder_layers)
encoder_freeze_up_to = num_encoder_layers - ENCODER_UNFREEZE_LAST_N

# First freeze everything in encoder
for param in model.encoder.parameters():
    param.requires_grad = False

# Then unfreeze the last N encoder layers
for i in range(encoder_freeze_up_to, num_encoder_layers):
    for param in encoder_layers[i].parameters():
        param.requires_grad = True

# Unfreeze encoder layernorm (important for adaptation)
if hasattr(model.encoder.encoder, 'layernorm'):
    for param in model.encoder.encoder.layernorm.parameters():
        param.requires_grad = True

print(f"  Encoder: {num_encoder_layers} layers total, "
      f"frozen={encoder_freeze_up_to}, unfrozen={ENCODER_UNFREEZE_LAST_N}")

# --- Decoder: Freeze all EXCEPT last N layers ---
decoder_layers = model.decoder.model.decoder.layers
num_decoder_layers = len(decoder_layers)
decoder_freeze_up_to = num_decoder_layers - DECODER_UNFREEZE_LAST_N

for i in range(decoder_freeze_up_to):
    for param in decoder_layers[i].parameters():
        param.requires_grad = False

for i in range(decoder_freeze_up_to, num_decoder_layers):
    for param in decoder_layers[i].parameters():
        param.requires_grad = True

# Always unfreeze output projection
for param in model.decoder.output_projection.parameters():
    param.requires_grad = True

# Unfreeze embedding layers (needed for new Hindi tokens)
for param in model.decoder.model.decoder.embed_tokens.parameters():
    param.requires_grad = True

print(f"  Decoder: {num_decoder_layers} layers total, "
      f"frozen={decoder_freeze_up_to}, unfrozen={DECODER_UNFREEZE_LAST_N}")

# --- Parameter summary ---
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"\n  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

# --- Model config ---
model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id

# ═══════════════════════════════════════════════════════════════
# Preprocessing
# ═══════════════════════════════════════════════════════════════
def preprocess_train(examples):
    """Training preprocessing with heavy augmentation."""
    images = [augment_image_heavy(img) for img in examples["image"]]
    pixel_values = processor(images=images, return_tensors="pt").pixel_values
    
    input_ids = processor.tokenizer(
        text=examples["text"],
        padding="max_length",
        max_length=MAX_SEQ_LENGTH,
        truncation=True
    ).input_ids
    
    labels = []
    decoder_input_ids = []
    for seq in input_ids:
        # labels: replace pad with -100
        labels.append([-100 if token == processor.tokenizer.pad_token_id else token for token in seq])
        # decoder_input_ids: shift right, prepend cls
        decoder_input_ids.append([processor.tokenizer.cls_token_id] + seq[:-1])
    
    examples["pixel_values"] = pixel_values
    examples["labels"] = labels
    examples["decoder_input_ids"] = decoder_input_ids
    return examples


def preprocess_eval(examples):
    """Evaluation preprocessing — no augmentation."""
    pixel_values = processor(images=examples["image"], return_tensors="pt").pixel_values
    
    input_ids = processor.tokenizer(
        text=examples["text"],
        padding="max_length",
        max_length=MAX_SEQ_LENGTH,
        truncation=True
    ).input_ids
    
    labels = []
    decoder_input_ids = []
    for seq in input_ids:
        # labels: replace pad with -100
        labels.append([-100 if token == processor.tokenizer.pad_token_id else token for token in seq])
        # decoder_input_ids: shift right, prepend cls
        decoder_input_ids.append([processor.tokenizer.cls_token_id] + seq[:-1])
    
    examples["pixel_values"] = pixel_values
    examples["labels"] = labels
    examples["decoder_input_ids"] = decoder_input_ids
    return examples


print("\n[5/6] Preprocessing datasets...")
train_dataset = train_dataset.map(
    preprocess_train, batched=True, 
    remove_columns=["image", "text"],
    desc="Augmenting train"
)
eval_dataset = eval_dataset.map(
    preprocess_eval, batched=True, 
    remove_columns=["image", "text"],
    desc="Processing eval"
)

# ═══════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════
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
    
    return {
        "cer": cer, 
        "wer": wer,
        "wrr": 1.0 - wer,   # Word Recognition Rate
        "crr": 1.0 - cer,   # Character Recognition Rate
    }

# ═══════════════════════════════════════════════════════════════
# Training Arguments — DANCE-optimized
# ═══════════════════════════════════════════════════════════════
print(f"\n[6/6] Setting up DANCE trainer...")

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    predict_with_generate=True,
    generation_num_beams=5,             # Beam search during eval (DANCE innovation)
    generation_max_length=MAX_SEQ_LENGTH,
    
    # Training schedule
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    
    # Optimizer
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine_with_restarts",   # Cosine with warm restarts
    warmup_steps=WARMUP_STEPS,
    weight_decay=0.01,
    label_smoothing_factor=LABEL_SMOOTHING,      # Label smoothing (DANCE innovation)
    
    # Precision
    fp16=torch.cuda.is_available(),
    
    # Evaluation & saving
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=10,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="cer",
    greater_is_better=False,
    
    # Misc
    seed=SEED,
    report_to="none",
    dataloader_num_workers=2,
)

trainer = Seq2SeqTrainer(
    model=model,
    processing_class=processor,
    args=training_args,
    compute_metrics=compute_metrics,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=default_data_collator,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=7)],
)

# ═══════════════════════════════════════════════════════════════
# Train!
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Starting DANCE-TrOCR Training!")
print(f"  Model: {BASE_MODEL}")
print(f"  Effective batch size: {BATCH_SIZE * GRAD_ACCUM_STEPS}")
print(f"  Epochs: {NUM_EPOCHS} (with early stopping, patience=7)")
print(f"  Label smoothing: {LABEL_SMOOTHING}")
print(f"  Beam search (eval): width=5")
print(f"  LR schedule: cosine with warm restarts")
print(f"  Encoder layers unfrozen: {ENCODER_UNFREEZE_LAST_N}")
print(f"  Decoder layers unfrozen: {DECODER_UNFREEZE_LAST_N}")
print("=" * 60 + "\n")

trainer.train()

# ═══════════════════════════════════════════════════════════════
# Save
# ═══════════════════════════════════════════════════════════════
final_dir = os.path.join(OUTPUT_DIR, "final")
model.save_pretrained(final_dir)
processor.save_pretrained(final_dir)

print(f"\n{'='*60}")
print(f"DANCE-TrOCR Training Complete!")
print(f"Model saved to: {final_dir}")
print(f"{'='*60}")
