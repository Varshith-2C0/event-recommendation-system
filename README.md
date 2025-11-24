## **Repository Description**

> Event Recommendation System using Content-Based Filtering (TF-IDF) and Embeddings.
> Provides top event recommendations based on user interests or query text.

---

## **README.md**

```markdown
# Event Recommendation System

A simple event recommendation system built using **Content-Based Filtering (TF-IDF)** and **Embeddings (Sentence Transformers)**.  
This project recommends relevant events based on user interests or keywords.

---

## Features

- **Content-Based Filtering**: Uses TF-IDF vectorization and cosine similarity to rank events.
- **Embeddings-Based Recommendations**: Uses Sentence Transformers to find semantically similar events.
- **Input**: User interests, query text, or sample profile.
- **Output**: Top recommended events with similarity scores.
- **Ranking/Explanation**: Shows event relevance based on similarity scores.

---

## Project Structure

```

event-recommendation-system/
│
├── data/
│   └── events_sample.csv         # Sample events dataset
│
├── src/
│   ├── **init**.py
│   ├── utils.py                  # Helper functions to load data and create corpus
│   ├── tfidf_recommender.py      # TF-IDF based recommender
│   └── embed_recommender.py      # Embeddings based recommender
│
├── requirements.txt
├── .gitignore
└── README.md

````

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/YourUsername/event-recommendation-system.git
cd event-recommendation-system
````

2. Create a virtual environment (optional but recommended):

```bash
python -m venv venv
.\venv\Scripts\activate   # Windows
source venv/bin/activate  # Mac/Linux
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### TF-IDF Recommender

```bash
python -m src.tfidf_recommender
```

### Embeddings Recommender

```bash
python -m src.embed_recommender
```

You can change the query inside the Python files:

```python
query = "data science python workshop"
```

---

## Example Output

```json
Query: data science python workshop
[
  {"event_id": 1, "title": "Intro to Data Science", "score": 0.84},
  {"event_id": 9, "title": "Data Visualization Workshop", "score": 0.33},
  {"event_id": 6, "title": "Web Dev Meetup", "score": 0.05},
  {"event_id": 4, "title": "Deep Learning Bootcamp", "score": 0.04},
  {"event_id": 2, "title": "Career Fair 2025", "score": 0.0}
]
```

---

## Notes

* The dataset `events_sample.csv` is a small sample; you can expand it.
* Embeddings require internet connection to download models the first time.

---

## License

This project is for **educational purposes**.

 
