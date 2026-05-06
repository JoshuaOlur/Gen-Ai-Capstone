# CS4985 Final Project Report

## Project Summary

This project implements a miniature LLM pipeline from scratch using PyTorch. The goal is to show the same development workflow used for larger language models while keeping the model small enough to train on a student laptop.

The chosen use case is an educational assistant that generates short explanations about LLM pipeline concepts. The topic is intentionally narrow so the model, training data, evaluation, and verification layer all fit the scope of a course project.

## Pipeline Stages

### 1. Use Case

The model focuses on concepts from generative AI and LLM development: tokenization, embeddings, self-attention, training, evaluation, RAG, verification, safety, and deployment.

### 2. Data Preparation

The project reads its corpus from the `data/` folder instead of hardcoding the training text in the Python file. The data preparation stage lowercases text, removes repeated whitespace, tokenizes the cleaned corpus, and splits the result into training and validation sets.

### 3. Tokenization

The project uses a character-level tokenizer implemented from scratch. Each unique character in the cleaned corpus receives an integer ID. This is simpler than Byte-Pair Encoding, but it is useful for demonstrating the tokenizer interface and the relationship between text and model-ready numerical tokens.

### 4. Model Architecture

The model is a decoder-only Transformer inspired by GPT-style language models. It includes:

- Token embeddings
- Positional embeddings
- Masked self-attention
- Multi-head attention
- Feed-forward layers
- Residual connections
- Layer normalization
- A language-model head for next-token prediction

The causal attention mask prevents the model from looking ahead at future tokens during training.

### 5. Training

Training uses self-supervised next-character prediction. The model receives a context window and learns to predict the following character at each position. The script includes a small pre-training stage over `data/pretrain.txt` and a smaller fine-tuning pass over course-style question and answer examples in `data/finetune.txt`.

### 6. Evaluation

The project estimates training loss, validation loss, and validation perplexity. It also includes a simple verification agent that compares generated text with trusted course facts from `data/trusted_facts.txt` using word overlap. This demonstrates why generated AI output should be checked against trusted information.

### 7. Deployment

FastAPI exposes the trained model through a local API:

- `GET /` returns a health message and use case.
- `GET /metrics` returns training and validation metrics.
- `POST /generate` accepts a prompt and returns generated text plus verification results.

## Results and Observations

Because the model and dataset are intentionally small, generated text may be noisy and should not be treated as factual. The implementation is valuable as a working demonstration of the LLM lifecycle rather than as a high-quality chatbot.

## Future Improvements

- Replace the character tokenizer with a BPE tokenizer.
- Train on a larger and better curated dataset.
- Add checkpointing and training plots.
- Add benchmark prompts and human evaluation.
- Improve the verification agent with retrieval over a larger trusted source set.
