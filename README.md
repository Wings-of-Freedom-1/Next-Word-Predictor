<div align="center">

# Next-Word Predictor

**Type a few words and an LSTM suggests what comes next, in the style of Shakespeare.**

A PyTorch language model trained from scratch, tracked with MLflow,<br>
and served through a FastAPI web app.

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-ready-000000?logo=vercel&logoColor=white)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [API](#api) · [Limitations](#limitations)

</div>

![Next-Word Predictor with live suggestions and the training curves](docs/images/predictor.png)

## Overview

Phone keyboards guess your next word from the words before it. This project builds a small version of that idea: a two-layer **LSTM** reads the last 10 tokens, scores every word in its vocabulary, and returns the three most likely.

| You type | The model suggests |
|---|---|
| `the king is` | **dead** (20%) |
| `what shall we` | **have** (11%), **do** (5%), **hear** (4%) |
| `my lord , i` | **am** (10%), **'ll** (8%), **will** (7%) |

### Highlights

- **Real-time suggestions.** Get suggestions while typing and easily insert them into your sentence by clicking a suggestion or pressing `Tab` to select the top result.
- **Training from scratch.** The model is trained on real text data without relying on pre-trained weights.
- **Experiment tracking with MLflow.** Training parameters, training loss, and validation loss are automatically recorded for every epoch.
- **Interactive model inspector.** Explore tensor shapes, visualize loss curves, and review the model's training configuration in one place.

## Quick start

You need **Python 3.10 to 3.12**. The trained model is included, so you do not have to train anything first.

```bash
git clone https://github.com/Wings-of-Freedom-1/Next-Word-Predictor.git
cd Next-Word-Predictor
pip install -r requirements.txt
uvicorn index:app --reload
```

Then open **http://127.0.0.1:8000**.

> [!NOTE]
> `requirements.txt` pins a CPU-only PyTorch build for Linux and Windows. On macOS, run `pip install torch fastapi uvicorn pydantic numpy` instead.

### Training it yourself

```bash
pip install mlflow nltk
python -m nltk.downloader punkt_tab
python train.py 
```

This overwrites `model.pth` and `vocab.pkl` with the new model.

### Viewing the experiments

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open **http://127.0.0.1:5000** and choose the `Vercel-Next-Word-Predictor-RealData` experiment.

## How it works

```mermaid
flowchart LR
    A["Your text"] --> B["Tokenize<br/>keep last 10"]
    B --> C["Token IDs<br/>(1, 10)"]
    C --> D["Embedding<br/>(1, 10, 100)"]
    D --> E["LSTM, 2 layers<br/>(1, 10, 256)"]
    E --> F["Last time step<br/>(1, 256)"]
    F --> G["Linear<br/>(1, 5001)"]
    G --> H["Softmax<br/>top 3 words"]
```

### 1. Prepare the text

The data is the [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) corpus. To keep training quick, the first 500,000 characters are used, which gives 113,324 tokens. The text is lower-cased and split with NLTK.

### 2. Build the vocabulary

The 5,000 most frequent tokens are kept. Everything else becomes `<UNK>` ("unknown"), making **5,001** entries. This keeps the model small enough to deploy, and only about 2.6% of tokens are lost to `<UNK>`.

### 3. Create training examples

A sliding window turns the text into questions and answers: 10 tokens in, the next token out.

```text
input   →  [ token 1, token 2, ... token 10 ]
target  →  token 11
```

This gives 113,314 examples. The first 80% are for training and the last 20% for validation, so the model is checked on a later part of the text.

### 4. The model

| Layer | Setting | Purpose |
|---|---|---|
| `nn.Embedding` | 5,001 × 100 | Turns each word into a vector of learned features |
| `nn.LSTM` | 2 layers, 256 units | Reads the words in order and remembers context |
| `nn.Linear` | 256 → 5,001 | Gives a score to every word in the vocabulary |

It has **2,678,285** trainable parameters.

### 5. Training

| Setting | Value |
|---|---|
| Loss | `CrossEntropyLoss` |
| Optimizer | Adam, learning rate 0.005 |
| Batch size | 64 |
| Epochs | 5 |

## Results

From the MLflow run `placid-wolf-847`:

| Epoch | Training loss | Validation loss |
|:---:|:---:|:---:|
| 1 | 5.6297 | 5.5671 |
| **2** | 5.0308 | **5.5399** (best) |
| 3 | 4.7511 | 5.5672 |
| 4 | 4.5257 | 5.6856 |
| 5 | 4.3141 | 5.8560 |

**The model overfits after epoch 2.** Training loss keeps falling while validation loss rises, which means it starts memorizing the training text instead of learning patterns that carry over. That is expected for a model with 2.7 million parameters and about 90,000 examples.

Accuracy of the included model on the validation set:

| Metric | Score |
|---|---|
| Correct word is the first suggestion | 15.0% |
| Correct word is in the top three | 26.1% |
| Baseline: always guess the most common token | 7.6% |

Language is open-ended, so many "wrong" suggestions are still sensible ones.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Web app |
| `POST` | `/predict` or `/api/predict` | Top three next words |

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "what shall we"}'
```

```json
{
  "predictions": [
    {"word": "have", "probability": 0.1101},
    {"word": "do", "probability": 0.0488},
    {"word": "hear", "probability": 0.0357}
  ]
}
```

Probabilities are rounded here. Inputs shorter than 10 tokens are padded with `<UNK>`, and longer ones keep only the last 10. Interactive documentation is at `/docs`.

## Project structure

```text
Next-Word-Predictor/
├── train.py            Data preparation, training and MLflow logging
├── index.py            FastAPI backend and model loading
├── index.html          Web app
├── model.pth           Trained weights
├── vocab.pkl           Word-to-ID vocabulary
├── dataset.txt         Tiny Shakespeare text
├── mlflow.db           Experiment history
├── requirements.txt    Dependencies for running the app
└── vercel.json         Vercel settings
```

## Limitations

- **Shakespeare only.** Modern phrases and names outside the vocabulary become `<UNK>`.
- **Short memory.** Only the last 10 tokens affect the prediction.
- **The final epoch is saved, not the best one.** Epoch 2 had the lowest validation loss.
- **Blank suggestions.** `<UNK>` is sometimes among the top three, and the page shows it as an empty row.
- **Contractions.** The app uses a simpler tokenizer than training did, so words such as `we'll` are split differently.

## Possible improvements

- Save the weights from the best epoch, or stop training early
- Add dropout and lower the learning rate to reduce overfitting
- Hide `<UNK>` from the suggestions
- Train on the full corpus, or on modern text
