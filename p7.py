# Sequence-Aware Recommender using LSTM on Last.fm Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

torch.manual_seed(42)

# 1. Load Last.fm dataset & keep top 100 most-listened artists
df = pd.read_csv("u.data.csv").iloc[:, :3]
df.columns = ["userId", "artistId", "rating"]
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna()

top_artists = df["artistId"].value_counts().head(100).index
df = df[df["artistId"].isin(top_artists)].copy()

# 2. Map artistIds to contiguous indices (0 to num_items - 1)
id2idx = {a: i for i, a in enumerate(top_artists)}
idx2id = {i: a for a, i in id2idx.items()}
df["item_idx"] = df["artistId"].map(id2idx)
num_items = len(id2idx)

# 3. Create sliding sequences of 4 artists -> next artist per user
seq_len = 4
X, y = [], []
for _, group in df.groupby("userId"):
    seq = group["item_idx"].tolist()
    for i in range(len(seq) - seq_len):
        X.append(seq[i : i + seq_len])
        y.append(seq[i + seq_len])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, y_train = torch.tensor(X_train, dtype=torch.long), torch.tensor(y_train, dtype=torch.long)
X_test, y_test = torch.tensor(X_test, dtype=torch.long), torch.tensor(y_test, dtype=torch.long)

# 4. Compact LSTM Next-Artist Predictor
class LSTMRec(nn.Module):
    def __init__(self, num_items, emb_dim=32, hidden_dim=64):
        super().__init__()
        self.emb = nn.Embedding(num_items, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_items)

    def forward(self, x):
        out, _ = self.lstm(self.emb(x))
        return self.fc(out[:, -1, :])

model = LSTMRec(num_items)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

# 5. Train model
losses = []
for epoch in range(25):
    model.train()
    optimizer.zero_grad()
    loss = criterion(model(X_train), y_train)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

# 6. Evaluate Hit Rate@5 and Hit Rate@10
model.eval()
with torch.no_grad():
    logits = model(X_test)
    top5 = torch.topk(logits, 5, dim=1).indices
    top10 = torch.topk(logits, 10, dim=1).indices
    hr5 = (top5 == y_test.unsqueeze(1)).any(dim=1).float().mean().item()
    hr10 = (top10 == y_test.unsqueeze(1)).any(dim=1).float().mean().item()

print(f"LSTM Next-Artist Evaluation (Last.fm) -> Hit Rate@5: {hr5:.4f} | Hit Rate@10: {hr10:.4f}\n")

# 7. Sample next-artist prediction
sample_seq = [f"Artist {idx2id[i.item()]}" for i in X_test[0]]
sample_preds = [f"Artist {idx2id[i.item()]}" for i in top5[0]]
print("Last 4 Listened Artists:", " -> ".join(sample_seq))
print("\nTop-5 Predicted Next Artists:")
for rank, artist_name in enumerate(sample_preds, 1):
    print(f"  {rank}. {artist_name}")

# 8. Plot Training Loss Curve
plt.plot(range(1, 26), losses, marker="o", color="purple")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Last.fm: LSTM Sequence Recommender Training Loss")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()


"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 7 - Sequence-Aware LSTM on Last.fm):

1. Summary:
   Built a PyTorch LSTM next-artist predictor on the top 100 most-listened Last.fm artists
   using sliding windows of 4 artists -> next artist, trained for 25 epochs with Cross-Entropy loss.

2. Result & Analysis:
   - Test Hit Rate@5: 0.0810 (8.1%) | Test Hit Rate@10: 0.1506 (15.1%), outperforming the
     5% and 10% random-guess baselines across 100 artists.
   - Training loss decreased smoothly from ~4.61 to ~4.38 over 25 epochs.
   - Given the sequence Artist 101479 -> 101684 -> 100894 -> 102892, the model predicted
     Artists 100714, 101403, 101646, 100539, and 100596 as the Top-5 next artists.

3. Discussion:
   Because u.data.csv has no timestamps, sequences reflect dataset ordering rather than true
   listening sessions. Even so, the LSTM learns co-listening transitions above random chance,
   though Hit Rates are lower than on timestamped clickstreams like Retailrocket.
"""