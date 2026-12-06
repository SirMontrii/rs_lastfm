# User-Based Collaborative Filtering on Last.fm Dataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load Last.fm dataset & standardize first 3 columns
df = pd.read_csv("u.data.csv").iloc[:, :3]
df.columns = ["userId", "artistId", "rating"]
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna()

# Keep active users & popular artists for fast, clean execution
top_u = df["userId"].value_counts().head(250).index
top_a = df["artistId"].value_counts().head(300).index
df = df[df["userId"].isin(top_u) & df["artistId"].isin(top_a)]

# 2. Train-test split & User-Artist matrix
train, test = train_test_split(df, test_size=0.2, random_state=42)
R = train.pivot_table(index="userId", columns="artistId", values="rating")
R_filled = R.fillna(0)
global_mean = train["rating"].mean()

# 3. Compute User-User Cosine Similarity
user_sim = pd.DataFrame(cosine_similarity(R_filled), index=R.index, columns=R.index)

# 4. Predict rating using weighted average of similar users
def predict_user(u, a):
    if u not in R.index or a not in R.columns: return global_mean
    r = R[a].dropna()
    s = user_sim.loc[u, r.index]
    return np.dot(s, r) / s.abs().sum() if s.abs().sum() > 0 else global_mean

# 5. Evaluate on test set
preds = [predict_user(u, a) for u, a in zip(test["userId"], test["artistId"])]
rmse = np.sqrt(mean_squared_error(test["rating"], preds))
mae = mean_absolute_error(test["rating"], preds)
print(f"User-Based CF (Last.fm) -> RMSE: {rmse:.4f} | MAE: {mae:.4f}\n")

# 6. Top-5 Recommended Artists for a sample user
u = R.index[0]
unseen = R.columns[R.loc[u].isna()]
recs = sorted([(a, predict_user(u, a)) for a in unseen], key=lambda x: x[1], reverse=True)[:5]

print(f"Top-5 Recommended Artists for User {u}:")
for rank, (artist_id, score) in enumerate(recs, 1):
    print(f"  {rank}. Artist: {artist_id} (Predicted Rating: {score:.2f})")


"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 1 - User-Based CF on Last.fm):

1. Summary:
   Implemented User-Based Collaborative Filtering on the Last.fm dataset (u.data.csv),
   filtered to the top 250 active listeners and 300 popular artists. Pairwise User-User
   Cosine Similarity was used to predict unseen artist listening scores.

2. Result & Analysis:
   - Test RMSE: 0.5652 | Test MAE: 0.3301.
   - Top-5 recommendations for User 2: Artists 100079 (1.21), 100696 (1.03),
     101706 (0.64), 101413 (0.63), and 100885 (0.62).

3. Discussion:
   Last.fm listening scores are continuous, right-skewed values (derived from play counts),
   which results in lower absolute RMSE/MAE values compared to 1–5 or 1–10 star scales.
   User-Based CF captures shared music tastes well but remains sensitive to listener sparsity.
"""