import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from sentence_transformers import SentenceTransformer
import numpy as np

# Load once at module level — avoids reloading on every function call
MODEL_NAME = "BAAI/bge-small-en-v1.5"
embedder = SentenceTransformer(MODEL_NAME)


def get_embedding(text: str) -> np.ndarray:
    """
    Convert a single string into a vector embedding.
    """
    return embedder.encode(text, normalize_embeddings=True)


def get_embeddings_batch(texts: list[str]) -> np.ndarray:
    """
    Convert a list of strings into embeddings in one batch.
    Faster than calling get_embedding() in a loop.
    """
    return embedder.encode(texts, normalize_embeddings=True, batch_size=32)


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Compute similarity between two vectors.
    Returns a float between 0.0 (no match) and 1.0 (identical).
    Since embeddings are normalized, dot product == cosine similarity.
    """
    return float(np.dot(vec1, vec2))


def get_top_matching_keywords(
    resume_text: str,
    keywords: list[str],
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """
    Given resume text and a list of keywords from JD,
    return top_k keywords most semantically similar to the resume.

    Used to find what's PRESENT in resume (inverse = what's MISSING).
    """
    resume_vec = get_embedding(resume_text)
    keyword_vecs = get_embeddings_batch(keywords)

    scores = []
    for keyword, kw_vec in zip(keywords, keyword_vecs):
        score = cosine_similarity(resume_vec, kw_vec)
        scores.append((keyword, round(score, 4)))

    # Sort by score descending
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]