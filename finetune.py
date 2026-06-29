"""
Fine-tune TinyLlama-1.1B on Alpaca instruction dataset
using QLoRA — runs locally on RTX 4060 (8GB VRAM)

Run: python finetune.py
"""

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig
from trl import SFTTrainer

# ─────────────────────────────────────────────
# CONFIG — tweak these as needed
# ─────────────────────────────────────────────
MODEL_NAME      = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATASET_NAME    = "tatsu-lab/alpaca"        # 52k instruction pairs
OUTPUT_DIR      = "./tinyllama-finetuned"
MAX_SEQ_LEN     = 512                       # keep low to fit 8GB VRAM
NUM_TRAIN_STEPS = 2000                    # ~1 hour on RTX 4060, increase for better results
BATCH_SIZE      = 4
GRAD_ACCUM      = 4                         # effective batch = 4 * 4 = 16
LR              = 2e-4

# ─────────────────────────────────────────────
# STEP 1 — Check GPU
# ─────────────────────────────────────────────
print("\n🔍 Checking GPU...")
if not torch.cuda.is_available():
    raise RuntimeError("❌ No CUDA GPU found. Make sure your drivers and CUDA toolkit are installed.")

gpu_name = torch.cuda.get_device_name(0)
vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"✅ GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB\n")

# ─────────────────────────────────────────────
# STEP 2 — Load Dataset
# ─────────────────────────────────────────────
print("📦 Loading dataset (Alpaca)...")
dataset = load_dataset(DATASET_NAME, split="train")

# Format each row as a single instruction-response string
def format_prompt(example):
    if example.get("input"):
        prompt = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    else:
        prompt = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return {"text": prompt}

dataset = dataset.map(format_prompt)
print(f"✅ Dataset loaded: {len(dataset)} examples\n")

# ─────────────────────────────────────────────
# STEP 3 — 4-bit Quantization Config (QLoRA)
# ─────────────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                          # load model in 4-bit
    bnb_4bit_quant_type="nf4",                  # NormalFloat4 — best for LLMs
    bnb_4bit_compute_dtype=torch.float16,       # compute in fp16
    bnb_4bit_use_double_quant=True,             # extra memory saving
)

# ─────────────────────────────────────────────
# STEP 4 — Load Model + Tokenizer
# ─────────────────────────────────────────────
print(f"🤖 Loading model: {MODEL_NAME} in 4-bit...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token   # TinyLlama has no pad token by default
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",                          # auto puts it on your GPU
    trust_remote_code=True,
)
model.config.use_cache = False                  # disable KV cache during training
print("✅ Model loaded\n")

# ─────────────────────────────────────────────
# STEP 5 — LoRA Config
# ─────────────────────────────────────────────
# LoRA adds small trainable matrices to attention layers
# Only these get updated — the base model stays frozen
lora_config = LoraConfig(
    r=16,                   # LoRA rank — higher = more capacity, more VRAM
    lora_alpha=32,          # scaling factor
    target_modules=[        # which layers to apply LoRA to
        "q_proj",
        "v_proj",
        "k_proj",
        "o_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ─────────────────────────────────────────────
# STEP 6 — Training Arguments
# ─────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    max_steps=NUM_TRAIN_STEPS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    fp16=True,                              # mixed precision training
    logging_steps=50,
    save_steps=250,
    save_total_limit=2,                     # keep only last 2 checkpoints
    warmup_steps=50,
    lr_scheduler_type="cosine",
    report_to="none",                       # disable wandb/tensorboard
    optim="paged_adamw_8bit",               # memory-efficient optimizer
)

# ─────────────────────────────────────────────
# STEP 7 — Train
# ─────────────────────────────────────────────
print("🚀 Starting training...\n")
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=lora_config,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LEN,
    tokenizer=tokenizer,
    args=training_args,
)

trainer.train()
print("\n✅ Training complete!")

# ─────────────────────────────────────────────
# STEP 8 — Save the LoRA adapter
# ─────────────────────────────────────────────
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"💾 Model saved to: {OUTPUT_DIR}")
print("\nDone! Run inference.py to chat with your model.")