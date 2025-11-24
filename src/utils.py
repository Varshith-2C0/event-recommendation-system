import pandas as pd

def load_events(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ['title', 'description', 'tags']:
        if col not in df.columns:
            df[col] = ''
    df = df.fillna('')
    return df

def make_corpus(df: pd.DataFrame, text_fields=['title', 'description', 'tags']):
    return df[text_fields].astype(str).agg(' '.join, axis=1)
