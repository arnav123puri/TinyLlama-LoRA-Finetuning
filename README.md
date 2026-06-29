# 🦙 TinyLlama LoRA Fine-Tuning

A complete end-to-end project demonstrating how to fine-tune **TinyLlama** using **LoRA (Low-Rank Adaptation)** with the Hugging Face ecosystem. The project includes training, inference, and a Flask-based web interface for interacting with the fine-tuned model.

---

## 🚀 Features

* Fine-tune TinyLlama using LoRA
* Parameter-Efficient Fine-Tuning (PEFT)
* Hugging Face Transformers
* TRL (Transformer Reinforcement Learning)
* 4-bit Quantization (BitsAndBytes)
* Flask Web Interface
* GPU Training (CUDA)

---

## 🛠 Tech Stack

* Python 3.10
* PyTorch
* Hugging Face Transformers
* PEFT
* TRL
* BitsAndBytes
* Flask
* HTML/CSS

---

## 📁 Project Structure

```text
LLM-FINETUNE/
│
├── app.py
├── finetune.py
├── inference.py
├── requirements.txt
├── templates/
│   └── index.html
│
├── tinyllama-finetuned/
│   ├── adapter_model.safetensors
│   ├── adapter_config.json
│   ├── tokenizer.json
│   └── ...
│
└── screenshots/
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/arnav123puri/TinyLlama-LoRA-Finetuning.git
cd TinyLlama-LoRA-Finetuning
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

### Windows

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🏋️ Fine-Tuning

Run:

```bash
python finetune.py
```

The trained LoRA adapter will be saved inside the `tinyllama-finetuned` directory.

---

## 💬 Run Inference

```bash
python inference.py
```

---

## 🌐 Launch the Web Interface

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

---

## 📷 Screenshots

Add screenshots of:

* Training process
* Chat interface
* Example responses

---

## 📈 Future Improvements

* Fine-tune larger models such as Qwen or Llama
* Add Retrieval-Augmented Generation (RAG)
* Improve dataset quality
* Deploy as a cloud application
* Add conversation history
* Benchmark against the base model

---

## 📄 License

This project is licensed under the MIT License.

---

## 👤 Author

**Arnav Puri**

GitHub: https://github.com/arnav123puri
