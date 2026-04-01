import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ------------------------------
# Precision@K function
# ------------------------------
def precision_at_k(recommended_items, relevant_items, k):
    top_k = recommended_items[:k]
    relevant_count = sum([1 for item in top_k if item in relevant_items])
    return relevant_count / k if k > 0 else 0.0

# ------------------------------
# Simple Collaborative Filtering Recommender
# ------------------------------
class SimpleRecommender:
    def __init__(self, interactions):
        self.interactions = interactions
        self.user_item_matrix = interactions.pivot(index='userId', columns='itemId', values='rating').fillna(0)
        self.similarity = cosine_similarity(self.user_item_matrix)
        self.similarity_df = pd.DataFrame(self.similarity, index=self.user_item_matrix.index, columns=self.user_item_matrix.index)
    
    def recommend(self, user_id, k=10):
        if user_id not in self.similarity_df.index:
            return []
        similar_users = self.similarity_df[user_id].sort_values(ascending=False).index[1:]
        user_ratings = self.user_item_matrix.loc[user_id]
        recommendations = pd.Series(dtype=float)
        for similar_user in similar_users:
            ratings = self.user_item_matrix.loc[similar_user]
            ratings = ratings[ratings > 0]
            recommendations = recommendations.add(ratings, fill_value=0)
        recommendations = recommendations[user_ratings == 0]
        return recommendations.sort_values(ascending=False).index.tolist()[:k]

# ------------------------------
# Main Execution
# ------------------------------
if __name__ == "__main__":
    # Sample data (for demonstration; replace with MovieLens or custom dataset)
    data = {
        'userId': [1,1,1,2,2,3,3,4,4,5],
        'itemId': [10,11,12,10,13,11,14,12,15,13],
        'rating': [5,4,5,4,5,3,4,5,4,2]
    }
    df = pd.DataFrame(data)

    # Train-test split
    train, test = train_test_split(df, test_size=0.4, random_state=42)
    recommender = SimpleRecommender(train)

    # Evaluate Precision@K
    k_values = [5, 10]
    results = {}

    for k in k_values:
        precision_scores = []
        for user in test['userId'].unique():
            recommended = recommender.recommend(user, k)
            relevant = test[(test['userId'] == user) & (test['rating'] >= 4)]['itemId'].tolist()
            if relevant:
                score = precision_at_k(recommended, relevant, k)
                precision_scores.append(score)
        results[k] = np.mean(precision_scores) if precision_scores else 0.0

    print("Precision@K Results:")
    for k, score in results.items():
        print(f"K={k}: Precision@{k} = {score:.2f}")
