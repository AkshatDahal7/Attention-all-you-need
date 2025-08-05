# 🔁 Transformer From Scratch (PyTorch)

A simple and modular implementation of the Transformer architecture, based on the groundbreaking paper **[“Attention is All You Need”](https://arxiv.org/abs/1706.03762)**.  
Built using **PyTorch**, this project is ideal for learning, experimenting, and understanding core ideas behind modern sequence modeling and attention mechanisms.

---

## 🚀 Features

- ✅ Encoder & Decoder architecture  
- ✅ Multi-Head Self-Attention  
- ✅ Scaled Dot-Product Attention  
- ✅ Positional Encoding  
- ✅ End-to-End training-ready structure  
- ✅ Modular codebase for easy extension & experimentation

---

## 📂 Project Structure

transformer/
├── model.py # Core Transformer class
├── layers.py # Attention, Feedforward, and LayerNorm modules
├── utils.py # Positional Encoding and helper functions
├── train.py # Optional training loop
└── README.md # You're here!


---

## 🧠 Requirements

- Python 3.8+
- [PyTorch](https://pytorch.org/)
- NumPy

Install dependencies:

bash
pip install torch numpy
from model import Transformer

model = Transformer(
    num_tokens=10000,
    d_model=512,
    n_heads=8,
    num_encoder_layers=6,
    num_decoder_layers=6
)
## 📚 Reference
Paper: Attention is All You Need – Vaswani et al., 2017

Video: YouTube Explanation by Umar Jamil
