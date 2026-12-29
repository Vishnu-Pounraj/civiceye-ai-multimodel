import hashlib
import re
from typing import Any, Dict, List, Optional

import numpy as np

from app.ai_pipeline.model_registry import model_registry
from app.core.constants import (
    CATEGORY_KEYWORDS,
    CATEGORY_PROTOTYPES,
    URGENCY_KEYWORDS,
)

EMBED_DIM = 384
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "here", "there",
    "near", "very", "been", "are", "was", "were", "has", "our", "your", "into",
    "please", "help", "fix", "issue", "problem", "complaint", "report", "city",
}


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _hash_embedding(text: str, dim: int = EMBED_DIM) -> List[float]:
    """
    Deterministic normalized bag-of-words + character-bigram hash embedding.
    Allows real cosine similarity duplicate detection even before PyTorch is installed.
    """
    tokens = _tokenize(text)
    if not tokens:
        return [0.0] * dim

    vec = np.zeros(dim, dtype=np.float32)
    for tok in tokens:
        if tok in STOPWORDS:
            continue
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        vec[h % dim] += 1.0
        # Light bigram signal to capture typos / morphological similarity
        for i in range(max(0, len(tok) - 2)):
            tri = tok[i : i + 3]
            ht = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=8).hexdigest(), 16)
            vec[ht % dim] += 0.25

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return [round(float(v), 5) for v in vec.tolist()]


def compute_embedding(text: str) -> tuple[List[float], str]:
    clean = (text or "").strip()
    if not clean:
        return [], model_registry.sentence_engine

    model = model_registry.get_sentence_model()
    if model is not None:
        try:
            vec = model.encode(clean, normalize_embeddings=True)
            return [round(float(v), 5) for v in vec.tolist()], model_registry.sentence_engine
        except Exception:
            pass
    return _hash_embedding(clean), "keyword_hash_fallback"


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0


def analyze_text(text: Optional[str]) -> Dict[str, Any]:
    """
    Analyze combined citizen text (+ English voice transcript):
      - Generates normalized semantic embedding for duplicate detection
      - Scores civic categories using prototype similarity + keyword hits
      - Extracts urgency score (0.0 - 1.0) and matched hazard keywords
    """
    clean = (text or "").strip()
    if not clean:
        return {
            "engine": model_registry.sentence_engine,
            "present": False,
            "top_category": None,
            "confidence": 0.0,
            "class_scores": {},
            "urgency_score": 0.0,
            "keywords": [],
            "embedding": None,
        }

    lower = clean.lower()
    embedding, engine = compute_embedding(clean)

    # Category scoring: prototype cosine similarity + keyword boost
    class_scores: Dict[str, float] = {}
    matched_keywords: List[str] = []

    for category, proto_text in CATEGORY_PROTOTYPES.items():
        if category == "other":
            continue
        proto_emb, _ = compute_embedding(proto_text)
        sim = max(0.0, _cosine(embedding, proto_emb))

        kw_hits = 0
        for kw in CATEGORY_KEYWORDS.get(category, []):
            if kw in lower:
                kw_hits += 1
                if kw not in matched_keywords:
                    matched_keywords.append(kw)

        kw_boost = min(0.55, kw_hits * 0.25)
        score = min(0.96, sim * 0.65 + kw_boost)
        if score > 0.08:
            class_scores[category] = round(score, 4)

    # Urgency score + hazard keywords
    urgency = 0.0
    for kw, weight in URGENCY_KEYWORDS.items():
        if kw in lower:
            urgency += weight
            if kw not in matched_keywords:
                matched_keywords.append(kw)
    urgency_score = round(min(1.0, urgency), 4)

    if class_scores:
        top_cat, top_conf = max(class_scores.items(), key=lambda kv: kv[1])
    else:
        top_cat, top_conf = "other", 0.30

    return {
        "engine": engine,
        "present": True,
        "top_category": top_cat,
        "confidence": round(top_conf, 4),
        "class_scores": class_scores,
        "urgency_score": urgency_score,
        "keywords": matched_keywords[:12],
        "embedding": embedding or None,
    }
