# BSLM Entity Classifier

Persian e-commerce product entity extraction built on the [BaSalam 610k product dataset](https://huggingface.co/datasets/BaSalam/bslm-product-entity-cls-610k). The repository explores three modeling approaches—fine-tuned `google/mt5-base` seq2seq generation, zero-shot LLM extraction with Pydantic validation, and multilingual embedding/spectral clustering—culminating in a fine-tuned mT5 model published on Hugging Face Hub.

## Published Model & Evaluation Results

- **Model (Hugging Face):** [`MittyN/bslm-entity-extraction-mt5-base-include-desc-normalized-tr243k`](https://huggingface.co/MittyN/bslm-entity-extraction-mt5-base-include-desc-normalized-tr243k)
- **Base Architecture:** `google/mt5-base` (Seq2Seq)
- **Dataset:** [`BaSalam/bslm-product-entity-cls-610k`](https://huggingface.co/datasets/BaSalam/bslm-product-entity-cls-610k)
- **Reference Challenge Repo:** [basalam/entity-classifier](https://github.com/basalam/entity-classifier)

| Metric | Score |
|---|---|
| Evaluation Loss | `0.0123` |
| Exact Match | `67.92%` |
| F1 Score | `88.99%` |

## Quick Inference Usage

```python
from transformers import pipeline

extractor = pipeline(
    "text2text-generation",
    model="MittyN/bslm-entity-extraction-mt5-base-include-desc-normalized-tr243k",
)

title = "گوشی موبایل سامسونگ مدل Galaxy A55 دو سیم کارت ظرفیت 256 گیگابایت"
description = "گوشی هوشمند سامسونگ با رم 8 گیگابایت و صفحه نمایش Super AMOLED"
prompt = f"title: {title} description: {description}"

output = extractor(prompt, max_length=64)[0]["generated_text"]
entity = output.replace("<extra_id_0>:", "").replace("<extra_id_0>", "").strip()
print(entity)
```

## Approaches Implemented

1. **mT5 Seq2Seq Fine-Tuning (`fine-tune/mt5.py`, `fine-tune/mt5_test_results.py`)**
   - Fine-tunes `google/mt5-base` with Hugging Face `Seq2SeqTrainer` (`learning_rate=3e-5`, `per_device_train_batch_size=8`, `weight_decay=0.01`, `num_train_epochs=3`, `max_length=128`, FP16 on CUDA).
   - Supports title-only or combined `title: <title> description: <description>` inputs, evaluates with `evaluate` ROUGE during training, and runs batched `text2text-generation` inference over held-out test splits.
2. **Zero-Shot LLM Extraction (`llm_approach.py`)**
   - Queries OpenAI (`gpt-4o-mini`) or Groq (`llama-3.2-11b-text-preview`) at `temperature=0` with a minimal JSON output schema validated via Pydantic (`Product`), logging token usage and latency per product.
3. **Multilingual Embeddings & Spectral Clustering (`compare_embedding_models.py`, `embeddings_semantic_similarity.py`, `text_tools.py`)**
   - Benchmarks four multilingual Sentence-Transformers (`LaBSE`, `distiluse-base-multilingual-cased-v2`, `paraphrase-multilingual-mpnet-base-v2`, `paraphrase-multilingual-MiniLM-L12-v2`).
   - Persists embeddings in ChromaDB (`paraphrase-multilingual-mpnet-base-v2`), groups products via cosine similarity + spectral clustering, and extracts representative entities after Persian stop-word and punctuation filtering (`text_tools.py`).

## Repository Structure

```text
BSLMEntityClassifier/
├── fine-tune/
│   ├── mt5.py                          # mT5 Seq2Seq fine-tuning & Hub upload
│   └── mt5_test_results.py             # Batched test-set inference & result export
├── llm_approach.py                     # Zero-shot OpenAI / Groq extraction with Pydantic
├── compare_embedding_models.py         # Multilingual embedding model comparison
├── embeddings_semantic_similarity.py   # ChromaDB indexing & spectral clustering
├── text_tools.py                       # Persian stop-word & punctuation filtering
├── constants.py                        # Default dataset, embedding model, and Chroma paths
├── dataset_review.py                   # Exploratory dataset inspection
├── load_dataset.py                     # Dataset loading helper
├── utils.py                            # Logging utilities
└── requirements.txt                    # Python dependencies
```

## Setup & Environment Variables

```bash
pip install -r requirements.txt
```

Create a `.env` file (or export environment variables) as needed for the script you run:

- `HF_TOKEN` — Required for Hugging Face Hub dataset/model uploads and Inference API calls.
- `OPENAI_API_KEY` — Required when running `llm_approach.py` with OpenAI models.
- `GROQ_API_KEY` — Required when running `llm_approach.py` with Groq models.
