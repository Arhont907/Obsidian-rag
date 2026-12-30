import os
from enum import StrEnum
from pathlib import Path
from typing import LiteralString

from dotenv import load_dotenv

load_dotenv()

DOCUMENT_DIR = Path("/home/yaroslav/Documents/Obsidian Library/3. Resourses/0. Атомы")
DATA_DIR = Path("src/data")

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSION_STR: LiteralString = "768"

DB_URL = os.environ["DB_URL"]


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"
