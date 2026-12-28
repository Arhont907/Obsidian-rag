import json
import re
from pathlib import Path

import yaml
from langchain_text_splitters import MarkdownHeaderTextSplitter

from obsidian_rag.config import DATA_DIR, DOCUMENT_DIR

TABLE_SEP_RE = TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
# ищет строку типа: "```python"
FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})([^`\r\n]*)$")


def split_by_headers(
    md_texts: list[str],
    texts_paths: list[Path],
    base_metas: list[dict] | None = None,
    output_path: Path = DATA_DIR / "chunks.jsonl",
) -> Path:
    """
    Режет список Markdown-текстов по заголовкам и пишет чанки + метаданные в JSONL.
    """

    output_path.parent.mkdir(exist_ok=True, parents=True)

    headers_to_split = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
        ("####", "h4"),
        ("#####", "h5"),
    ]

    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split, strip_headers=False)

    with output_path.open(mode="w", encoding="utf-8") as f:
        for doc_idx, md_text in enumerate(md_texts):
            doc_meta = base_metas[doc_idx] if base_metas and doc_idx < len(base_metas) else {}
            doc_path = str(texts_paths[doc_idx])
            chunks = splitter.split_text(text=md_text)

            for chunk in chunks:
                headers = list(chunk.metadata.values())

                record = {
                    "doc_path": doc_path,  # путь к заметке
                    "chunk_index": "/".join(headers),  # последовательность заголовков h1/h2/h3/...
                    "text": chunk.page_content,
                    "metadata": {**doc_meta, **chunk.metadata},
                }
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return output_path


def extract_frontmatter(md_text: str) -> tuple[dict, str]:
    """Вырезает yaml-frontmatter(свойства) из md файла"""
    lines = md_text.splitlines(keepends=True)
    if not lines:
        return {}, md_text

    first = lines[0].lstrip("\ufeff").strip()
    if first != "---":
        return {}, md_text

    for i in range(1, len(lines)):
        if lines[i].strip() in ("---", "..."):
            raw_yaml = "".join(lines[1:i])
            body = "".join(lines[i + 1 :])
            try:
                parsed = yaml.safe_load(raw_yaml)
                meta = parsed if isinstance(parsed, dict) else {}
            except yaml.YAMLError:
                meta = {}
            return meta, body
    return {}, md_text


def extract_code_block(md_text: str, prefix: str = "CODE") -> tuple[list[str], str]:
    """Вырезает блоки кода из md-текста и заменяет их заглушками вида CODE_i"""

    lines = md_text.splitlines(keepends=True)
    masked = []
    blocks = []

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        start = FENCE_OPEN_RE.match(line)
        if not start:
            i += 1
            masked.append(line)
            continue

        fence = start.group(1)
        f_char = fence[0]
        f_len = len(fence)

        buf = [line]
        i += 1
        while i < n:
            buf.append(lines[i])
            stripped = lines[i].strip()
            if len(stripped) == f_len and set(stripped) == {f_char}:
                i += 1
                break
            i += 1

        idx = len(blocks)
        blocks.append("".join(buf))
        masked.append(f"@@{prefix}_{idx}@@\n")

    return blocks, "".join(masked)


def extract_table(md_text: str, prefix: str = "TABLE") -> tuple[list[str], str]:
    """Вырезает таблицы из md-текста и заменяет их заглушками вида TABLE_i"""
    lines = md_text.splitlines(keepends=True)
    masked: list[str] = []
    blocks: list[str] = []

    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        is_table = i + 1 < n and "|" in line and TABLE_SEP_RE.match(lines[i + 1]) is not None
        if not is_table:
            masked.append(line)
            i += 1
            continue

        buf = [line, lines[i + 1]]
        i += 2
        while i < n and lines[i].strip() and "|" in lines[i]:
            buf.append(lines[i])
            i += 1

        idx = len(blocks)
        blocks.append("".join(buf))
        masked.append(f"@@{prefix}_{idx}@@\n")

    return blocks, "".join(masked)


def restore_blocks(text: str, blocks: list[str], prefix: str) -> str:
    for idx, block in enumerate(blocks):
        token = f"@@{prefix}_{idx}@@"
        # Учитываем возможный перевод строки после токена, чтобы не плодить пустые строки
        text = text.replace(f"{token}\n", block).replace(token, block)
    return text


if __name__ == "__main__":
    paths = sorted(DOCUMENT_DIR.rglob(pattern="*.md"))
    md_texts = [path.read_text(encoding="utf-8") for path in paths]
    split_by_headers(md_texts=md_texts, texts_paths=paths)
