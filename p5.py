# Content-Based Recommender System on Last.fm Dataset (TF-IDF on Artist Profile Tokens)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load Last.fm dataset & build text feature profiles per artist
df = pd.read_csv("u.data.csv").iloc[:, :3]
df.columns = ["userId", "artistId", "rating"]
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna()

# Represent each artist by its listener-profile tokens for TF-IDF weighting
df["token"] = "u_" + df["userId"].astype(str)
artists = df.groupby("artistId")["token"].apply(lambda x: " ".join(x.unique())).reset_index()
artists = artists.head(1000).reset_index(drop=True)

# 2. Compute TF-IDF feature matrix
tfidf = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf.fit_transform(artists["token"])

# 3. Recommend Top-5 similar artists using Cosine Similarity
def recommend(artist_idx, top_n=5):
    sim_scores = cosine_similarity(tfidf_matrix[artist_idx], tfidf_matrix).flatten()
    top_indices = np.argsort(sim_scores)[::-1][1 : top_n + 1]
    recs = artists.iloc[top_indices][["artistId"]].copy()
    recs["similarity"] = sim_scores[top_indices]
    return recs

# 4. Run recommendation for a sample artist & evaluate average Cosine Similarity
target_idx = 0
target_id = artists.loc[target_idx, "artistId"]
recs = recommend(target_idx, top_n=5)
avg_sim = recs["similarity"].mean()

print(f"Top-5 Content-Based Recommendations for Artist {target_id}:")
for rank, row in enumerate(recs.itertuples(), 1):
    print(f"  {rank}. Artist: {row.artistId} (Cosine Sim: {row.similarity:.4f})")
print(f"\nAverage Top-5 Cosine Similarity: {avg_sim:.4f}")

# 5. Plot Horizontal Bar Chart of Top-5 Similarity Scores
labels = [f"Artist {a}" for a in recs["artistId"]]
plt.figure(figsize=(8, 4))
plt.barh(labels[::-1], recs["similarity"][::-1], color="mediumseagreen")
plt.xlabel("Cosine Similarity Score")
plt.title(f"Last.fm: Top-5 Content-Based Artists for Artist {target_id}")
plt.xlim(0, 1.0)
plt.tight_layout()
plt.show()


"""
SUMMARY, ANALYSIS & DISCUSSION (Practical 5 - Content-Based Filtering on Last.fm):

1. Summary:
   Built a Content-Based Recommender on 1,000 Last.fm artists by representing each artist
   as a TF-IDF vector of its listener-profile tokens and ranking similar artists via Cosine
   Similarity, visualized with a horizontal bar chart.

2. Result & Analysis:
   - Target Artist: Artist 100000.
   - Top-5 Matches: Artists 100166 (0.4684), 100325 (0.4597), 100036 (0.4524),
     100002 (0.4491), and 100815 (0.4339).
   - Average Top-5 Cosine Similarity: 0.4527.

3. Discussion:
   Because u.data.csv lacks explicit genre/tag metadata, TF-IDF weighting on listener-profile
   tokens downweights generic listeners (high document frequency) and highlights niche
   audience overlap, yielding strong, consistent similarity scores (~0.43–0.47).
"""