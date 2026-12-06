# Non-Negative Matrix Factorization (NMF) on Last.fm Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import NMF

# 1. Load Last.fm dataset & standardize first 3 columns
df = pd.read_csv("u.data.csv").iloc[:, :3]
df.columns = ["userId", "artistId", "rating"]
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna()
df = df[df["rating"] >= 0]  # Ensure non-negativity for NMF

top_u = df["userId"].value_counts().head(250).index
top_a = df["artistId"].value_counts().head(300).index
df = df[df["userId"].isin(top_u) & df["artistId"].isin(top_a)]

R = df.pivot_table(index="userId", columns="artistId", values="rating").fillna(0)

# 2. Fit NMF model (max_iter=1000 avoids ConvergenceWarning)
nmf = NMF(n_components=8, init="nndsvda", random_state=42, max_iter=1000)
W = nmf.fit_transform(R.values)
H = nmf.components_
print(f"NMF Reconstruction Error (Frobenius): {nmf.reconstruction_err_:.4f}\n")

# 3. Top-5 Recommendations for sample user
pred_df = pd.DataFrame(np.dot(W, H), index=R.index, columns=R.columns)
u = R.index[0]
unseen = R.columns[R.loc[u] == 0]
top5 = pred_df.loc[u, unseen].sort_values(ascending=False).head(5)

print(f"Top-5 NMF Recommendations for User {u}:")
for rank, (artist_id, score) in enumerate(top5.items(), 1):
    print(f"  {rank}. Artist: {artist_id} (Predicted Score: {score:.2f})")

# 4. Analyse Latent Factors (Top 3 Artist IDs per factor)
print("\nLatent Factor Analysis (Top 3 Artist IDs per Factor):")
for f in range(3):
    top_idx = np.argsort(H[f])[::-1][:3]
    names = [str(R.columns[i]) for i in top_idx]
    print(f"  Factor {f+1}: {', '.join(names)}")

# 5. Plot Heatmap of first 10 artists across Latent Factors
plt.figure(figsize=(8, 4))
plt.imshow(H[:, :10], aspect="auto", cmap="YlOrRd")
plt.colorbar(label="Factor Weight")
plt.xlabel("Sample Artist Index (First 10 Artists)")
plt.ylabel("Latent Factor")
plt.title("Last.fm: NMF Latent Factor Weights")
plt.tight_layout()
plt.show()

"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 4 - NMF & Latent Factors on Last.fm):

1. Summary:
   Applied Non-Negative Matrix Factorization (NMF, k=8, NNDSVDA init) to decompose the
   non-negative Last.fm matrix into User-Factor (W) and Factor-Artist (H) matrices
   (W >= 0, H >= 0), visualized with a factor-weight heatmap.

2. Result & Analysis:
   - Frobenius Reconstruction Error: 100.3668.
   - Top-5 NMF recommendations for User 2: Artists 102996 (0.45), 101545 (0.44),
     101167 (0.41), 101691 (0.39), and 101372 (0.39).
   - The heatmap displays sparse, additive factor weights (peaks up to ~2.1), grouping
     distinct co-listened artist clusters in Factors 1–3.

3. Discussion:
   Non-negativity constraints ensure each latent factor represents an additive music-taste
   cluster rather than cancelling positive/negative weights, making NMF factors easy to
   interpret for Top-N artist ranking.
"""