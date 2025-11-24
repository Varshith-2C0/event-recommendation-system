import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.utils import load_events, make_corpus

class TFIDFRecommender:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.event_vectors = None
        self.df = None

    def fit(self, df):
        self.df = df.reset_index(drop=True)
        corpus = make_corpus(self.df)
        self.event_vectors = self.vectorizer.fit_transform(corpus)

    def recommend(self, user_input, top_n=5):
        user_vec = self.vectorizer.transform([user_input])
        sims = cosine_similarity(user_vec, self.event_vectors).flatten()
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
    rec = TFIDFRecommender()
    rec.fit(df)
    query = "web development bootcamp"
    print("Query:", query)
    print(rec.recommend(query))
