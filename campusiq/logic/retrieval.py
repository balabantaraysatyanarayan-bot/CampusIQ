"""
Question matching with NumPy.

This is NOT a generative AI model. It is a small "search engine":
1. Every row of the knowledge table becomes a vector of word weights.
2. Your question becomes a vector in the same space.
3. Cosine similarity (a dot product) tells us which row is closest.

Later you can replace this file with a real ML / LLM model and the rest of
the website will keep working, because app.py only calls Retriever.search().
"""
import re
import numpy as np
import pandas as pd

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "of", "to", "in", "on", "for", "and", "or",
    "what", "which", "who", "how", "why", "when", "where", "do", "does", "did", "can", "i",
    "me", "my", "we", "you", "your", "it", "this", "that", "with", "about", "explain", "tell",
    "give", "please", "between", "difference", "vs", "get", "should", "would", "be", "by",
}


def stem(word: str) -> str:
    """Very small stemmer: joins -> join, queues -> queue."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9\+\#]+", str(text).lower())
    return [stem(w) for w in words if w not in STOPWORDS and len(w) > 1]


class Retriever:
    """Find the table rows that best match a text query."""

    def __init__(self, df: pd.DataFrame, key_col: str, title_col: str, text_col: str):
        self.df = df.reset_index(drop=True)

        # Build one weighted word-count list per row.
        # Keywords count 3x, the title 2x, the answer text 1x.
        docs = []
        for _, row in self.df.iterrows():
            tokens = (tokenize(row[key_col]) * 3
                      + tokenize(row[title_col]) * 2
                      + tokenize(row[text_col]))
            docs.append(tokens)

        self.vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
        counts = np.zeros((len(docs), len(self.vocab)))
        for r, tokens in enumerate(docs):
            for w in tokens:
                counts[r, self.vocab[w]] += 1

        # IDF: rare words matter more than common ones.
        doc_freq = (counts > 0).sum(axis=0)
        self.idf = np.log((len(docs) + 1) / (doc_freq + 1)) + 1
        weighted = counts * self.idf
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.matrix = weighted / norms          # every row now has length 1

    def search(self, query: str, top_k: int = 3, min_score: float = 0.12,
               boost_col: str | None = None, boost_value: str | None = None) -> pd.DataFrame:
        vec = np.zeros(len(self.vocab))
        for w in tokenize(query):
            if w in self.vocab:
                vec[self.vocab[w]] += 1
        vec = vec * self.idf
        length = np.linalg.norm(vec)
        if length == 0:
            return self.df.iloc[0:0].assign(score=[])
        scores = self.matrix @ (vec / length)    # cosine similarity for all rows at once

        if boost_col and boost_value:
            scores = scores + 0.08 * (self.df[boost_col] == boost_value).to_numpy()

        order = np.argsort(scores)[::-1][:top_k]
        order = [i for i in order if scores[i] >= min_score]
        result = self.df.iloc[order].copy()
        result["score"] = np.round(np.minimum(scores[order], 1.0) * 100).astype(int)
        return result