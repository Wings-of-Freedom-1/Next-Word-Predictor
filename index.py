import os
import re
import pickle
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

dir_path = os.path.dirname(os.path.realpath(__file__))

class NextWordLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=256, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        embeds = self.embedding(x)
        lstm_out, _ = self.lstm(embeds)
        logits = self.fc(lstm_out[:, -1, :])
        return logits

model_path = os.path.join(dir_path, "model.pth")
vocab_path = os.path.join(dir_path, "vocab.pkl")

with open(vocab_path, "rb") as f:
    vocab = pickle.load(f)

model = NextWordLSTM(vocab_size=len(vocab))
model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=False))
model.eval()

idx_to_word = {v: k for k, v in vocab.items()}
seq_len = 10

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return FileResponse(os.path.join(dir_path, "index.html"))

class PredictRequest(BaseModel):
    text: str

@app.post("/predict")
@app.post("/api/predict")
def predict(req: PredictRequest):
    # Matches NLTK tokenization without needing external downloads on Vercel
    tokens = re.findall(r"[a-z0-9']+|[^\w\s]", req.text.lower())

    if len(tokens) < seq_len:
        tokens = ["<UNK>"] * (seq_len - len(tokens)) + tokens
    else:
        tokens = tokens[-seq_len:]

    input_ids = torch.tensor([[vocab.get(t, vocab.get("<UNK>", 0)) for t in tokens]])

    with torch.no_grad():
        logits = model(input_ids)
        probs = torch.softmax(logits, dim=1)
        top_probs, top_indices = probs.topk(3, dim=1)

    results = []
    for i in range(3):
        word = idx_to_word[top_indices[0][i].item()]
        probability = top_probs[0][i].item()
        results.append({"word": word, "probability": probability})

    return {"predictions": results}
