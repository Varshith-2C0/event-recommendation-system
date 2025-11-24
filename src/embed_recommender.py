import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from src.utils import load_events, make_corpus

class EmbedRecommender:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = None
        self.df = None

    def fit(self, df):
        self.df = df.reset_index(drop=True)
        corpus = make_corpus(self.df).tolist()
        self.embeddings = self.model.encode(corpus, convert_to_numpy=True)

    def recommend(self, user_input, top_n=5):
        user_emb = self.model.encode([user_input], convert_to_numpy=True)
        sims = cosine_similarity(user_emb, self.embeddings).flatten()
        idx = np.argsort(-sims)[:top_n]
        results = []
        for i in idx:
            results.append({
                'event_id': int(self.df.loc[i, 'event_id']),
                'title': str(self.df.loc[i, 'title']),
                'score': float(sims[i])
            })
        return results

if __name__ == '__main__':
    df = load_events('data/events_sample.csv')
    rec = EmbedRecommender()
    rec.fit(df)
    query = "deep learning workshop"
    print("Query:", query)
    print(rec.recommend(query))
