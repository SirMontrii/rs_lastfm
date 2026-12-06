# SVD Matrix Factorization on Last.fm Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load Last.fm dataset & standardize first 3 columns
df = pd.read_csv("u.data.csv").iloc[:, :3]
df.columns = ["userId", "artistId", "rating"]
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna()

top_u = df["userId"].value_counts().head(250).index
top_a = df["artistId"].value_counts().head(300).index
df = df[df["userId"].isin(top_u) & df["artistId"].isin(top_a)]

# 2. Train-test split & mean-centered User-Artist matrix
train, test = train_test_split(df, test_size=0.2, random_state=42)
R = train.pivot_table(index="userId", columns="artistId", values="rating")
global_mean = train["rating"].mean()
r_min, r_max = df["rating"].min(), df["rating"].max()

user_means = R.mean(axis=1)
R_centered = R.sub(user_means, axis=0).fillna(0).values

# 3. SVD evaluation function (dynamically clipped to dataset rating bounds)
def eval_svd(k):
    U, sigma, Vt = svds(R_centered, k=k)
    pred_mat = np.dot(np.dot(U, np.diag(sigma)), Vt) + user_means.values.reshape(-1, 1)
    pred_df = pd.DataFrame(np.clip(pred_mat, r_min, r_max), index=R.index, columns=R.columns)
    
    preds = [pred_df.loc[u, a] if (u in pred_df.index and a in pred_df.columns) else global_mean
             for u, a in zip(test["userId"], test["artistId"])]
    return np.sqrt(mean_squared_error(test["rating"], preds)), mean_absolute_error(test["rating"], preds), pred_df

# 4. Evaluate across different latent factor counts (k)
ks = [5, 10, 20, 30, 50]
rmses = []
for k in ks:
    rmse, mae, _ = eval_svd(k)
    rmses.append(rmse)
    print(f"k={k:2d} -> RMSE: {rmse:.4f} | MAE: {mae:.4f}")

# 5. Top-5 Predicted Artists for sample user using best k
best_k = ks[np.argmin(rmses)]
_, _, best_pred = eval_svd(best_k)
u = R.index[0]
unseen = R.columns[R.loc[u].isna()]
top5 = best_pred.loc[u, unseen].sort_values(ascending=False).head(5)

print(f"\nBest k={best_k} | Top-5 Predicted Artists for User {u}:")
for rank, (artist_id, score) in enumerate(top5.items(), 1):
    print(f"  {rank}. Artist: {artist_id} (Predicted Rating: {score:.2f})")

# 6. Plot RMSE vs Latent Factors (k)
plt.plot(ks, rmses, marker="o", color="teal")
plt.xlabel("Number of Latent Factors (k)")
plt.ylabel("Test RMSE")
plt.title("Last.fm: SVD Performance vs Latent Factors (k)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()

"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 3 - SVD Matrix Factorization on Last.fm):

1. Summary:
   Applied Truncated SVD to the mean-centered Last.fm User-Artist listening matrix across
   k = [5, 10, 20, 30, 50] latent factors, clipped reconstructed scores to dataset bounds,
   and plotted Test RMSE vs. k.

2. Result & Analysis:
   - Best performance occurred at k=5 (RMSE: 0.5200, MAE: 0.2807), outperforming both
     User-Based CF (RMSE: 0.5652) and Item-Based CF (RMSE: 0.5496).
   - Test RMSE increased monotonically as k grew (0.5232 at k=10 -> 0.5479 at k=50),
     clearly illustrating overfitting when too many latent dimensions are retained.
   - Top-5 recommendations for User 2: Artists 100079 (0.78), 101055 (0.53), 103632 (0.40),
     106827 (0.38), and 101545 (0.35).

3. Discussion:
   Low-rank SVD (k=5) filters out noise in sparse Last.fm listening counts and captures
   broad musical taste dimensions more accurately than neighborhood-based CF.
"""