import json
import os
import sys
from itertools import islice
from pathlib import Path
import time
from typing import Iterable

import psycopg
from google import genai
from google.genai.types import EmbedContentConfig
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.rows import TupleRow

from obsidian_rag.config import (
    DATA_DIR,
    DB_URL,
    DIMENSION_STR,
    DOCUMENT_DIR,
    EMBEDDING_MODEL,
    EmbeddingTaskType,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent



def get_chunk(chunks_path: Path, start_pos: int = 0):
    with chunks_path.open(mode="r", encoding="utf-8") as f:
        for pos, line in enumerate(islice(f, start_pos, None), start=start_pos):
            if line.strip():
                yield pos, json.loads(line)


def batched(iterable: Iterable, batch_size: int):
    it = iter(iterable)
    while True:
        chunk = list(islice(it, batch_size))
        if not chunk:
            break
        yield chunk



def embed(client: genai.Client, text: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    """
    Генерирует векторное представление для списка строк
    """
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=EmbedContentConfig(task_type=task_type, output_dimensionality=int(DIMENSION_STR)),
    )
    embeddings = response.embeddings or []
    return [embedding.values for embedding in embeddings if embedding.values is not None]


def index_documents(
    jsonl_path: Path, 
    client: genai.Client, 
    batch_size: int = 20,
    start_pos: int = 0) -> None:
    """
    Создает векторнуб БД, векторизует туда документы
    """

    try:
        with psycopg.connect(conninfo=DB_URL) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(
                    # Безопасный тип
                    sql.SQL(
                        """
                        CREATE TABLE IF NOT EXISTS chunks (
                            id SERIAL PRIMARY KEY,
                            source_pos INTEGER UNIQUE,
                            content TEXT NOT NULL,
                            embedding vector({dim}) NOT NULL
                        )
                        """
                    ).format(dim=sql.SQL(DIMENSION_STR))
                )
                conn.commit()

            
                for batch in batched(iterable=get_chunk(chunks_path=jsonl_path, start_pos=start_pos), batch_size=batch_size):

                    positions = [pos for pos, _ in batch]
                    texts = [chunk['text'] for _, chunk in batch]

                    start_time = time.time()

                    while True: # необходимо из-за ограницений бесплатного тарифа, без - просто vectors
                        try: 
                            vectors = embed(
                                client=client, 
                                text=texts, 
                                task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT
                            )
                            break
                        except genai.errors.ClientError as err:
                            if getattr(err, 'code') != 429:
                                raise
                            wait_time = max(5.0, 65.0 - (time.time() - start_time))
                            print(f"429, ждём {wait_time:.1f}с и повторяем батч {positions[0]}..{positions[-1]}")
                            time.sleep(wait_time)
                            start_time = time.time()

                    rows = [
                        (pos, text, Vector(vector)) 
                        for pos, text, vector in zip(positions, texts, vectors)
                    ]

                    cur.executemany(
                        # %s - это метка параметра для драйвера БД
                        query="""
                            INSERT INTO chunks (source_pos, content, embedding)
                            VALUES (%s, %s, %s)
                            ON CONFLICT (source_pos) DO NOTHING
                        """,
                        params_seq=rows,
                    )
                    conn.commit()
                    print(f"Проиндексированы позиции: {positions[0]} - {positions[-1]}")
                    time.sleep(2)
    finally:
        client.close()


def search(question: str, client: genai.Client, top_k: int = 3, ) -> list[TupleRow]:
    """Возвращает top_k ближайших по расстоянию куска для вопроса question"""
    question_vector = Vector(
        embed(
            client=client, 
            text=[question], 
            task_type=EmbeddingTaskType.RETRIEVAL_QUERY
        )[0]
    )

    with psycopg.connect(conninfo=DB_URL) as conn:
        register_vector(conn)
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

    jsonl_path = DATA_DIR / "chunks.jsonl"
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    if "index" in sys.argv:
        index_documents(
            jsonl_path=jsonl_path, 
            client=client,
            batch_size=5, 
            start_pos=890)
        print("База проиндексирована")
        return

    while True:
        question = input("Введите запрос: ")
        for id, content, distance in search(question=question, client=client):
            print(f"ID: {id} | Distance: {distance}")
            print(content)
            print("-------------------------------------")


if __name__ == "__main__":
    main()
