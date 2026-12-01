import json
import math
import os
import re
import urllib.request
from pathlib import Path

from langchain_core.tools import tool

MODEL = "gemini-embedding-2"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:embedContent"
ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "data" / "index.json"
KNOWLEDGE = ROOT / "knowledge"


def embed(text):
    """Call Gemini embedContent REST API and return a 768-dim vector."""
    body = {
        "model": f"models/{MODEL}",
        "content": {"parts": [{"text": text}]},
        "output_dimensionality": 768,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": os.environ["GEMINI_API_KEY"],
        },
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.load(response)["embedding"]["values"]


def cosine(a, b):
    """Compute cosine similarity between two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b) or 1)


def load_markdown_chunks():
    """Load `## ` sections from all markdown files in knowledge/."""
    chunks = []
    if not KNOWLEDGE.exists():
        return chunks
    for path in sorted(KNOWLEDGE.glob("*.md")):
        raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        for section in raw.split("\n## ")[1:]:
            title, _, body = section.partition("\n")
            text = body.strip()[:2000]
            if text:
                chunks.append({
                    "source": path.name,
                    "title": title.strip(),
                    "text": text,
                })
    return chunks


def _keyword_search(query):
    """Fallback word-overlap search when vector index or GEMINI_API_KEY is missing."""
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    chunks = load_markdown_chunks()
    scored = []
    for chunk in chunks:
        haystack = set(re.findall(r"[a-z0-9]+", f"{chunk['title']} {chunk['text']}".lower()))
        score = len(words & haystack)
        scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {"source": c["source"], "title": c["title"], "text": c["text"][:800]}
        for _, c in scored[:3]
    ]


@tool
def search_knowledge(query: str) -> list:
    """Search the fitness and nutrition notes. Returns passages with sources."""
    if INDEX.exists() and os.getenv("GEMINI_API_KEY"):
        try:
            chunks = json.loads(INDEX.read_text(encoding="utf-8"))
            if chunks:
                vector = embed(f"task: search result | query: {query}")
                ranked = sorted(chunks, key=lambda c: cosine(vector, c["vector"]), reverse=True)
                return [
                    {"source": c["source"], "title": c["title"], "text": c["text"][:800]}
                    for c in ranked[:3]
                ]
        except Exception:
            pass
    return _keyword_search(query)

