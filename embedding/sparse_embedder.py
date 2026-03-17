import asyncio
import math
import json
import re
from collections import Counter
from pathlib import Path
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()

BM25_K1 = 1.5
BM25_B = 0.75

_vocabulary = {}
_idf_scores = {}
_avg_doc_len = 0.0
_doc_count = 0

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at",
    "to", "for", "of", "with", "by", "from", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "shall", "can", "need", "dare", "ought",
    "this", "that", "these", "those", "i", "you", "he", "she",
    "it", "we", "they", "what", "which", "who", "whom", "how",
    "when", "where", "why", "all", "each", "every", "both",
    "few", "more", "most", "other", "some", "such", "no", "not",
    "only", "same", "so", "than", "too", "very", "just", "as",
    "if", "then", "because", "while", "although", "though",
    "into", "through", "during", "before", "after", "above",
    "below", "between", "out", "off", "over", "under", "again",
}


def _tokenize(text: str) -> list:
    emails = re.findall(r'\b[\w.-]+@[\w.-]+\.\w+\b', text)
    phones = re.findall(r'\b\d{10}\b', text)
    tokens = re.findall(r'\b[a-zA-Z0-9]+\b', text.lower())
    tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    for email in emails:
        tokens.extend(email.lower().replace('@', ' ').replace('.', ' ').split())
    for phone in phones:
        tokens.append(phone)
    return tokens


def build_bm25_index(chunks: list) -> None:
    global _vocabulary, _idf_scores, _avg_doc_len, _doc_count

    if not chunks:
        return

    logger.info(f"Building BM25 index from {len(chunks)} chunks")

    tokenized_docs = [_tokenize(c.get("content", "")) for c in chunks]
    _doc_count = len(tokenized_docs)
    doc_lengths = [len(t) for t in tokenized_docs]
    _avg_doc_len = sum(doc_lengths) / max(_doc_count, 1)

    all_words = set()
    for tokens in tokenized_docs:
        all_words.update(tokens)
    _vocabulary = {word: idx for idx, word in enumerate(sorted(all_words))}

    doc_freq = Counter()
    for tokens in tokenized_docs:
        for token in set(tokens):
            doc_freq[token] += 1

    _idf_scores = {}
    for word, df in doc_freq.items():
        _idf_scores[word] = math.log((_doc_count - df + 0.5) / (df + 0.5) + 1)

    logger.info(f"BM25 index built — vocab size: {len(_vocabulary)}, avg doc length: {_avg_doc_len:.1f}")


def embed_sparse_document(text: str) -> dict:
    if not _vocabulary or not text:
        return {}

    tokens = _tokenize(text)
    doc_len = len(tokens)
    tf_counts = Counter(tokens)
    sparse_vector = {}

    for word, tf in tf_counts.items():
        if word not in _vocabulary or word not in _idf_scores:
            continue
        token_idx = _vocabulary[word]
        idf = _idf_scores[word]
        tf_bm25 = (
            tf * (BM25_K1 + 1) /
            (tf + BM25_K1 * (1 - BM25_B + BM25_B * doc_len / max(_avg_doc_len, 1)))
        )
        bm25_score = idf * tf_bm25
        if bm25_score > 0:
            sparse_vector[token_idx] = round(bm25_score, 4)

    return sparse_vector


def embed_sparse_query(text: str) -> dict:
    if not _vocabulary or not text:
        return {}

    tokens = _tokenize(text)
    sparse = {}
    for word in set(tokens):
        if word in _vocabulary and word in _idf_scores:
            sparse[_vocabulary[word]] = _idf_scores[word]
    return sparse


def embed_chunks_sparse(chunks: list) -> list:
    if not chunks:
        return []

    if not _vocabulary:
        build_bm25_index(chunks)

    logger.info(f"Generating sparse vectors for {len(chunks)} chunks")

    for chunk in chunks:
        content = chunk.get("content", "")
        chunk_type = chunk.get("chunk_type", "text")

        if chunk_type == "image" and not chunk.get("ocr_text"):
            chunk["sparse_vector"] = {}
            continue

        # Fixed — no doc_index argument
        chunk["sparse_vector"] = embed_sparse_document(content)

    logger.info("Sparse embedding complete")
    return chunks


def save_bm25_index(save_dir=None) -> None:
    save_path = Path(save_dir or settings.data_index_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    index_file = save_path / "bm25_index.json"
    state = {
        "vocabulary": _vocabulary,
        "idf_scores": _idf_scores,
        "avg_doc_len": _avg_doc_len,
        "doc_count": _doc_count,
    }
    with open(index_file, "w", encoding="utf-8") as f:
        json.dump(state, f)
    logger.info(f"BM25 index saved to {index_file}")


def load_bm25_index(save_dir=None) -> bool:
    global _vocabulary, _idf_scores, _avg_doc_len, _doc_count

    load_path = Path(save_dir or settings.data_index_dir)
    index_file = load_path / "bm25_index.json"

    if not index_file.exists():
        logger.warning(f"BM25 index file not found: {index_file}")
        return False

    try:
        with open(index_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        _vocabulary = state["vocabulary"]
        _idf_scores = state["idf_scores"]
        _avg_doc_len = state["avg_doc_len"]
        _doc_count = state["doc_count"]
        logger.info(f"BM25 index loaded — vocab: {len(_vocabulary)}, docs: {_doc_count}")
        return True
    except Exception as e:
        logger.error(f"Failed to load BM25 index: {e}")
        return False


async def embed_sparse_query_async(query: str) -> dict:
    return await asyncio.to_thread(embed_sparse_query, query)


async def embed_chunks_sparse_async(chunks: list) -> list:
    return await asyncio.to_thread(embed_chunks_sparse, chunks)
