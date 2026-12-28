import os
import sys
from pathlib import Path

import psycopg
from google import genai
from google.genai.types import EmbedContentConfig
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.rows import TupleRow

from src.obsidian_rag.config import (
    DB_URL,
    DIMENSION_STR,
    DOCUMENT_DIR,
    EMBEDDING_MODEL,
    EmbeddingTaskType,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent


def embed(text: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    """
    Генерирует векторное представление для списка строк
    """
    with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=EmbedContentConfig(task_type=task_type, output_dimensionality=int(DIMENSION_STR)),
        )

    embeddings = response.embeddings or []
    return [embedding.values for embedding in embeddings if embedding.values is not None]


def index_documents(doc_dir: Path) -> None:
    """
    Создает векторнуб БД, векторизует туда документы
    """
    paths = doc_dir.rglob("*.md")  # rglob обходит рекурсивно
    texts = [path.read_text(encoding="utf-8") for path in paths]
    vectors = embed(text=texts, task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT)

    with psycopg.connect(conninfo=DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(conn)
            cur.execute(
                # Безопасный тип
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS chunks (
                        id SERIAL PRIMARY KEY,
                        content TEXT NOT NULL,
                        embedding vector({dim}) NOT NULL
                    )
                    """
                ).format(dim=sql.SQL(DIMENSION_STR))
            )

            vectors = embed(text=texts, task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT)

            for text, vector in zip(texts, vectors):
                cur.execute(
                    # %s - это метка параметра для драйвера БД
                    """
                        INSERT INTO chunks (content, embedding)
                        VALUES (%s, %s) 
                    """,
                    (text, Vector(vector)),
                )


def search(question: str, top_k: int = 3) -> list[TupleRow]:
    """Возвращает top_k ближайших по расстоянию куска для вопроса question"""
    question_vector = Vector(embed(text=[question], task_type=EmbeddingTaskType.RETRIEVAL_QUERY)[0])

    with psycopg.connect(conninfo=DB_URL) as conn:
        with conn.cursor() as cur:
            result = cur.execute(
                # %s - это метка параметра для драйвера БД
                """
                        SELECT id, content, embedding <=> %s AS distance
                        FROM chunks
                        ORDER BY distance
                        LIMIT %s
                    """,
                (question_vector, top_k),
            ).fetchall()
    return result


def main():
    if "index" in sys.argv:
        index_documents(doc_dir=DOCUMENT_DIR)
        print("База проиндексирована")
        return

    while True:
        question = input("Введите запрос: ")
        for id, content, distance in search(question=question):
            print(f"ID: {id} | Distance: {distance}")
            print(content)
            print("-------------------------------------")


if __name__ == "__main__":
    main()
