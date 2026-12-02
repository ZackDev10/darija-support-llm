# 🇲🇦 Darija Support LLM (`Qwen2.5-1.5B-Instruct` QLoRA)

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ZackDev10%2Fqwen2.5--1.5b--darija--support--lora-yellow)](https://huggingface.co/ZackDev10/qwen2.5-1.5b-darija-support-lora)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--1.5B--Instruct-blue)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end domain adaptation and LLM engineering pipeline that fine-tunes **`Qwen/Qwen2.5-1.5B-Instruct`** via **4-bit QLoRA** to act as a technical customer support assistant in **Moroccan Darija (Arabizi)**—Latin script mixed with Arabic numerals (`3`, `7`, `9`) and French/English technical terminology.

---

## 🎯 Problem & Motivation

General-purpose small language models (1.5B–3B parameters) frequently default to Modern Standard Arabic (Fusha) or hallucinate troubleshooting steps when prompted in Moroccan Arabizi. This project addresses both failure modes through:
1. **Curated + Synthetic Dialect Expansion:** Combining domain-specific support interactions with schema-validated synthetic Arabizi pairs generated via Groq (`openai/gpt-oss-120b`).
2. **Parameter-Efficient Fine-Tuning (QLoRA):** Adapting all linear projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) on a single T4 GPU.
3. **Automated LLM-as-a-Judge Evaluation:** Benchmarking outputs across a 20-case golden test set (`TC-001` to `TC-020`) scored on **Technical Accuracy**, **Dialect Authenticity**, and **Support Tone**.

---

## 🏗️ Project Architecture

```text
darija-support-llm/
├── darija-lora-adapter/
│   └── final/                  # Adapter config & chat template (weights hosted on HF Hub)
├── data/
│   └── processed/
│       ├── train.jsonl         # 80 curated seed interactions
│       ├── train_expanded.jsonl# 366 synthetic Groq-generated Arabizi cases
│       ├── train_final.jsonl   # Merged 446-example training dataset
│       └── val.jsonl           # 20 validation examples
├── eval/
│   ├── reports/                # Baseline & fine-tuned outputs + judge score reports
│   ├── golden_set.json         # 20-case benchmark suite
│   ├── harness.py              # Evaluation runner
│   ├── judge.py                # Automated Groq LLM-as-a-Judge scorer
│   └── rubric.py               # Scoring criteria (Accuracy, Dialect, Tone)
├── src/
│   ├── generate_dataset.py     # Synthetic Arabizi dataset generator with JSON validation
│   ├── inference.py            # Local/Colab adapter inference runner
│   ├── prompts.py              # System prompt definitions
│   └── train.py                # QLoRA SFT training script
├── tests/                      # Unit tests for data and evaluation modules
└── requirements.txt
