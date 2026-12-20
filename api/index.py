import torch
import torch.nn as nn
import pickle
import nltk
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os

import nltk
nltk.data.path.append("/tmp")
nltk.download("punkt", download_dir="/tmp", quiet=True)
nltk.download("punkt_tab", download_dir="/tmp", quiet=True)
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.responses import FileResponse

@app.get("/")
def home():
    return FileResponse("index.html")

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

# Load paths
dir_path = os.path.dirname(os.path.realpath(__file__))
model_path = os.path.join(dir_path, '..', 'model.pth')
vocab_path = os.path.join(dir_path, '..', 'vocab.pkl')

vocab = {}
model = None
idx_to_word = {}

# Try to load model, but don't crash if it's missing (for initial testing)
try:
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    model = NextWordLSTM(vocab_size=len(vocab))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    idx_to_word = {v: k for k, v in vocab.items()}
    seq_len = 10
except Exception as e:
    print(f"Warning: Model not loaded. Did you run train.py? Error: {e}")

class PredictRequest(BaseModel):
    text: str

@app.post("/predict")
@app.post("/api/predict")
def predict(req: PredictRequest):
    if model is None:
        return {"predictions": [{"word": "model_not_found", "probability": 1.0}]}

    tokens = nltk.word_tokenize(req.text.lower())
    
    if len(tokens) < seq_len:
        tokens = ['<UNK>'] * (seq_len - len(tokens)) + tokens
    else:
        tokens = tokens[-seq_len:]
        
    input_ids = torch.tensor([[vocab.get(t, vocab.get('<UNK>', 0)) for t in tokens]])
    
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
