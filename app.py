"""
Flask web UI for TinyLlama fine-tuned model — with conversation memory
Run: python app.py
Then open: http://localhost:5000
"""

import torch
from flask import Flask, render_template, request, jsonify, stream_with_context, Response
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer
from peft import PeftModel
from threading import Thread
import json

app = Flask(__name__)

# ─────────────────────────────────────────────
# Load model once at startup
# ─────────────────────────────────────────────
BASE_MODEL  = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_DIR = "./tinyllama-finetuned"

# Max turns to keep in memory (older ones get trimmed to save VRAM)
MAX_HISTORY_TURNS = 6

print("🤖 Loading model...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)

model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()
print("✅ Model ready — visit http://localhost:5000\n")


# ─────────────────────────────────────────────
# Build prompt from full conversation history
# ─────────────────────────────────────────────
def build_prompt(history: list[dict]) -> str:
    """
    history = [
      {"role": "user",  "content": "hi"},
      {"role": "model", "content": "Hello!"},
      ...
    ]
    Builds a single string with all turns so the model sees context.
    """
    system = (
        "You are a helpful assistant. Give clear, concise answers. "
        "Do not add hashtags or unnecessary filler.\n\n"
    )
    prompt = system

    for turn in history:
        if turn["role"] == "user":
            prompt += f"### Instruction:\n{turn['content']}\n\n"
        else:
            prompt += f"### Response:\n{turn['content']}\n\n"

    # Leave the final response open for the model to complete
    prompt += "### Response:\n"
    return prompt


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data    = request.get_json()
    history = data.get("history", [])   # full conversation from frontend
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"error": "Empty message"}), 400

    # Append current user message to history
    history.append({"role": "user", "content": message})

    # Trim to last N turns to avoid hitting VRAM limit
    if len(history) > MAX_HISTORY_TURNS * 2:
        history = history[-(MAX_HISTORY_TURNS * 2):]

    prompt = build_prompt(history)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to("cuda")

    def generate_stream():
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=150,
            temperature=0.6,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.5,
            pad_token_id=tokenizer.eos_token_id,
        )
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()

        for token in streamer:
            yield f"data: {json.dumps({'token': token})}\n\n"

        yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(generate_stream()),
        mimetype="text/event-stream"
    )


if __name__ == "__main__":
    app.run(debug=False, port=5000, threaded=True)