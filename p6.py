# Hybrid Recommender System (CF + Content-Based TF-IDF) on Last.fm Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load Last.fm dataset & filter to active users and popular artists
df = pd.read_csv("u.data.csv").iloc[:, :3]
df.columns = ["userId", "artistId", "rating"]
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna()

top_u = df["userId"].value_counts().head(250).index
top_a = df["artistId"].value_counts().head(300).index
df = df[df["userId"].isin(top_u) & df["artistId"].isin(top_a)]

# 2. Train-test split & User-Artist matrix
train, test = train_test_split(df, test_size=0.2, random_state=42)
R = train.pivot_table(index="userId", columns="artistId", values="rating")
global_mean = train["rating"].mean()

# 3. Collaborative Filtering (Item-Item Cosine Similarity on ratings)
cf_sim = pd.DataFrame(cosine_similarity(R.fillna(0).T), index=R.columns, columns=R.columns)

# 4. Content-Based Filtering (TF-IDF on training listener-profile tokens)
train_tok = train.copy()
train_tok["token"] = "u_" + train_tok["userId"].astype(str)
artist_text = train_tok.groupby("artistId")["token"].apply(lambda x: " ".join(x.unique()))
feat_text = artist_text.reindex(R.columns).fillna("unknown")
tfidf_mat = TfidfVectorizer().fit_transform(feat_text)
cb_sim = pd.DataFrame(cosine_similarity(tfidf_mat), index=R.columns, columns=R.columns)

# 5. Similarity-weighted predictor
def predict(u, a, sim_mat):
    if u not in R.index or a not in R.columns: return global_mean
    r = R.loc[u].dropna()
    s = sim_mat.loc[a, r.index]
    return np.dot(s, r) / s.abs().sum() if s.abs().sum() > 0 else global_mean

# 6. Evaluate Content-Based, Collaborative, and Weighted Hybrid
cf_preds = np.array([predict(u, a, cf_sim) for u, a in zip(test["userId"], test["artistId"])])
cb_preds = np.array([predict(u, a, cb_sim) for u, a in zip(test["userId"], test["artistId"])])
alpha = 0.7
hyb_preds = alpha * cf_preds + (1 - alpha) * cb_preds

models = {"Content-Based": cb_preds, "Collaborative (CF)": cf_preds, f"Hybrid (a={alpha})": hyb_preds}
rmses = []
for name, preds in models.items():
    rmse = np.sqrt(mean_squared_error(test["rating"], preds))
    mae = mean_absolute_error(test["rating"], preds)
    rmses.append(rmse)
    print(f"{name:18s} -> RMSE: {rmse:.4f} | MAE: {mae:.4f}")

# 7. Top-5 Hybrid Recommendations for sample user
u = R.index[0]
unseen = R.columns[R.loc[u].isna()]
recs = sorted([(a, alpha * predict(u, a, cf_sim) + (1 - alpha) * predict(u, a, cb_sim)) for a in unseen],
              key=lambda x: x[1], reverse=True)[:5]

print(f"\nTop-5 Hybrid Recommended Artists for User {u}:")
for rank, (artist_id, score) in enumerate(recs, 1):
    print(f"  {rank}. Artist: {artist_id} (Predicted Rating: {score:.2f})")

# 8. Plot RMSE Comparison Bar Chart
plt.bar(models.keys(), rmses, color=["coral", "steelblue", "mediumseagreen"], width=0.5)
plt.ylabel("Test RMSE (Lower is Better)")
plt.title("Last.fm: Content-Based vs CF vs Hybrid")
plt.ylim(min(rmses) - 0.05, max(rmses) + 0.05)
plt.tight_layout()
plt.show()


"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 6 - Hybrid Recommender on Last.fm):

1. Summary:
   Combined Item-Based Collaborative Filtering (rating similarity) and Content-Based
   Filtering (TF-IDF on training listener-profile tokens) via weighted hybridization
   (r_hat = 0.7 * CF + 0.3 * CB) on the same 20% Last.fm test split.

2. Result & Analysis:
   - Content-Based      -> RMSE: 0.5599 | MAE: 0.3034
   - Collaborative (CF) -> RMSE: 0.5496 | MAE: 0.2974
   - Hybrid (a=0.7)     -> RMSE: 0.5524 | MAE: 0.2991
   - Top-5 Hybrid recommendations for User 2: Artists 103020 (0.34), 100700 (0.33),
     101065 (0.32), 103218 (0.32), and 101055 (0.32).

3. Discussion:
   Hybridization improved accuracy over standalone Content-Based filtering and closely
   matched CF. Because both signals originate from u.data.csv (without external music tags),
   CF already captures most of the predictive variance, while the hybrid weight stabilizes
   predictions across sparse artist pairs.
"""