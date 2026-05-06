# Mini LLM Pipeline From Scratch

CS4985 GenAI: Theories & Practices final project.

This project builds a small language-model pipeline from scratch in PyTorch. It is intentionally compact enough to run on a laptop while still showing the same stages used in larger LLM projects: use-case definition, data preparation, tokenization, model architecture, training, evaluation, and deployment.

## Use Case

The model is a small educational assistant for explaining LLM pipeline concepts, such as tokenization, embeddings, self-attention, training, evaluation, RAG, verification, and deployment.

## Workflow Coverage

| Assignment stage | Project implementation |
| --- | --- |
| Define the use case | `USE_CASE` describes an educational LLM-concepts assistant. |
| Data preparation | Course-topic text is loaded from `data/`, cleaned, normalized, tokenized, and split into train/validation data. |
| Tokenization | `CharacterTokenizer` maps text characters to integer token IDs and back. |
| Model architecture | `MiniGPT` implements a decoder-only Transformer with embeddings, positional embeddings, masked self-attention, feed-forward layers, residual connections, and layer normalization. |
| Training | The model trains with next-character prediction. The script includes a small pre-training stage and a course-topic fine-tuning pass. |
| Evaluation | Training and validation loss are estimated, validation perplexity is reported, and generated output is checked by a simple verification agent. |
| Deployment | FastAPI exposes `/generate` for generation and `/metrics` for evaluation metrics. |

## Files

- `mini_llm_pipeline.py` - main implementation.
- `Group project.py` - compatibility launcher for the original file name.
- `data/pretrain.txt` - base training corpus.
- `data/finetune.txt` - course-topic fine-tuning examples.
- `data/trusted_facts.txt` - trusted facts used by the verification agent.
- `requirements.txt` - Python dependencies.
- `.gitignore` - ignores local environments, caches, and trained model artifacts.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Run the Demo

```powershell
python mini_llm_pipeline.py --prompt "Explain what a transformer is" --tokens 120
```

To force fresh training:

```powershell
python mini_llm_pipeline.py --train
```

The first run creates `mini_llm_model.pt`. This file is ignored by git because it is a generated model artifact.

## Change the Data

Edit the text files in `data/` to change what the model trains on:

- Put general training text in `data/pretrain.txt`.
- Put focused question/answer examples in `data/finetune.txt`.
- Put one verification fact per line in `data/trusted_facts.txt`.

By default, the project reads the local `data/` folder next to `mini_llm_pipeline.py`. To use another folder, set `MINI_LLM_DATA_DIR` before running the script.

```powershell
$env:MINI_LLM_DATA_DIR = "C:\path\to\my\data"
python mini_llm_pipeline.py --train
```

## Run the API

```powershell
uvicorn mini_llm_pipeline:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

Example API request:

```powershell
curl -X POST "http://127.0.0.1:8000/generate" `
  -H "Content-Type: application/json" `
  -d "{\"prompt\":\"What is tokenization?\",\"max_new_tokens\":80}"
```

## Limitations

This is a learning-scale model, not a production LLM. It uses a tiny text corpus and a character tokenizer, so its generated text can be noisy. The important project goal is demonstrating the full pipeline and explaining how each part works.
