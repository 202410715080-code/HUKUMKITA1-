import json
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CORPUS_JSON_PATH = Path("data/processed/korpus_hukum.json")
embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
client = chromadb.PersistentClient(path="data/chroma_db_uud")
collection = client.get_collection("uud_1945_collection")

PAGE_CONTINUATION_SUFFIX = re.compile(
    r"\s+(?:Pasal\s+\d+[A-Z]?\s+|[a-z]\.\s+[^.\r\n]*?)"
    r"(?:\.\s*){2,}\s*$",
    re.IGNORECASE,
)
_CORPUS_TEXT_CACHE: dict[str, str] = {}
_CORPUS_CACHE_SIGNATURE: tuple[int, int] | None = None

    
def clean_page_continuation(text: str) -> str:
    return PAGE_CONTINUATION_SUFFIX.sub("", text).strip()


def processed_article_texts() -> dict[str, str]:
    global _CORPUS_TEXT_CACHE, _CORPUS_CACHE_SIGNATURE
    try:
        stat = CORPUS_JSON_PATH.stat()
    except FileNotFoundError:
        return {}

    signature = (stat.st_mtime_ns, stat.st_size)
    if signature != _CORPUS_CACHE_SIGNATURE:
        with CORPUS_JSON_PATH.open("r", encoding="utf-8") as file:
            corpus = json.load(file)
        texts = {}
        for article in corpus:
            article_id = article.get("id")
            text = article.get("teks_verbatim", article.get("teks", ""))
            if article_id and text and article_id not in texts:
                texts[article_id] = clean_page_continuation(text)
        _CORPUS_TEXT_CACHE = texts
        _CORPUS_CACHE_SIGNATURE = signature
    return _CORPUS_TEXT_CACHE


def retrieve_articles(
    query: str, top_k: int = 3, source_filter: str | None = None
):
    q_vec = embedder.encode([query]).tolist()
    if source_filter:
        results = collection.query(
            query_embeddings=q_vec,
            n_results=top_k,
            where={"sumber": source_filter},
        )
    else:
        results = collection.query(query_embeddings=q_vec, n_results=top_k)
    
    items = []
    corpus_texts = processed_article_texts()
    for i in range(len(results["ids"][0])):
        article_id = results["ids"][0][i]
        items.append({
            "id": article_id,
            "sumber": results["metadatas"][0][i]["sumber"],
            "bab": results["metadatas"][0][i]["bab"],
            "pasal": results["metadatas"][0][i]["pasal"],
            "teks": corpus_texts.get(
                article_id, clean_page_continuation(results["documents"][0][i])
            ),
            "distance": results["distances"][0][i]
        })
    return items


def get_article_by_id(article_id: str) -> dict[str, str] | None:
    results = collection.get(
        ids=[article_id],
        include=["documents", "metadatas"],
    )
    if not results["ids"]:
        return None

    metadata = results["metadatas"][0]
    return {
        "id": results["ids"][0],
        "sumber": metadata["sumber"],
        "bab": metadata["bab"],
        "pasal": metadata["pasal"],
        "teks": clean_page_continuation(results["documents"][0]),
    }


def get_source_article_counts() -> dict[str, int]:
    results = collection.get(include=["metadatas"])
    counts = {}
    for metadata in results["metadatas"]:
        source = metadata.get("sumber")
        if source:
            counts[source] = counts.get(source, 0) + 1
    return counts

def source_has_articles(source: str) -> bool:
    results = collection.get(where={"sumber": source}, include=["metadatas"])
    return bool(results["ids"])

def index_articles(articles: list[dict[str, str]]) -> int:
    unique_articles = {article["id"]: article for article in articles}
    if not unique_articles:
        raise ValueError("Dokumen tidak berisi pasal yang dapat diindeks.")

    documents = [article["teks_verbatim"] for article in unique_articles.values()]
    embeddings = embedder.encode(documents, show_progress_bar=True).tolist()
    collection.upsert(
        ids=list(unique_articles),
        embeddings=embeddings,
        documents=documents,
        metadatas=[
            {
                "sumber": article["sumber"],
                "bab": article["bab"],
                "pasal": article["pasal"],
            }
            for article in unique_articles.values()
        ],
    )
    return len(unique_articles)

def remove_source_articles(source: str) -> None:
    collection.delete(where={"sumber": source})
