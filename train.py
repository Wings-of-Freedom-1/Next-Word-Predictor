import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import nltk
import mlflow
import mlflow.pytorch
import urllib.request
import os
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter

nltk.download('punkt')

# ==========================================
# 1. DOWNLOAD REAL DATASET
# ==========================================
# We use a public tech/gaming text dataset from a GitHub raw URL
DATASET_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_FILE = "dataset.txt"

if not os.path.exists(DATA_FILE):
    print("Downloading dataset...")
    urllib.request.urlretrieve(DATASET_URL, DATA_FILE)

with open(DATA_FILE, "r", encoding="utf-8") as f:
    text = f.read()[:500000] # Limit to first 500k chars to keep training fast

tokens = nltk.word_tokenize(text.lower())
print(f"Total words in dataset: {len(tokens)}")

# ==========================================
# 2. BUILD VOCABULARY & LIMIT IT
# ==========================================
# If vocab is too large, Vercel will crash. We limit to top 5000 words.
counter = Counter(tokens)
vocab = {word: idx for idx, (word, freq) in enumerate(counter.most_common(5000))}
vocab['<UNK>'] = len(vocab)

# Convert tokens to IDs (replace rare words with <UNK>)
token_ids = [vocab.get(t, vocab['<UNK>']) for t in tokens]

seq_len = 10
sequences = []
for i in range(len(token_ids) - seq_len):
    seq = token_ids[i:i+seq_len]
    target = token_ids[i+seq_len]
    sequences.append((seq, target))

# Split into Training (80%) and Validation (20%) sets
split_idx = int(len(sequences) * 0.8)
train_seqs = sequences[:split_idx]
val_seqs = sequences[split_idx:]

train_dataset = TensorDataset(torch.tensor([s[0] for s in train_seqs]), torch.tensor([s[1] for s in train_seqs]))
val_dataset = TensorDataset(torch.tensor([s[0] for s in val_seqs]), torch.tensor([s[1] for s in val_seqs]))

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# ==========================================
# 3. DEFINE MODEL
# ==========================================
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

# ==========================================
# 4. TRAIN & LOG WITH MLFLOW
# ==========================================
mlflow.set_experiment("Vercel-Next-Word-Predictor-RealData")

with mlflow.start_run():
    model = NextWordLSTM(len(vocab))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    mlflow.log_params({"lr": 0.005, "epochs": 5, "seq_len": seq_len, "vocab_size": len(vocab)})
    
    epochs = 5
    for epoch in range(epochs):
        # Training Phase
        model.train()
        total_train_loss = 0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        avg_train_loss = total_train_loss / len(train_loader)
        
        # Validation Phase
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                loss = criterion(model(batch_x), batch_y)
                total_val_loss += loss.item()
        avg_val_loss = total_val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # Log BOTH to MLflow (This satisfies the Viva requirement!)
        mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
        mlflow.log_metric("val_loss", avg_val_loss, step=epoch)

    # Save files
    torch.save(model.state_dict(), "model.pth")
    with open("vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
        
    dummy_input = torch.randint(0, len(vocab), (1, seq_len))
    mlflow.pytorch.log_model(
        model,
        name="model",
        input_example=dummy_input,
        serialization_format="pickle",
    )
    print("Saved model.pth and vocab.pkl successfully!")