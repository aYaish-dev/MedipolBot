from __future__ import annotations

import argparse
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from medipolbot.config import get_config
from medipolbot.sources import Source, load_sources


USER_AGENT = "MedipolBot academic project (+https://www.medipol.edu.tr/)"


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def approx_token_count(text: str) -> int:
    words = text.split()
    if not words:
        return 0
    return max(1, int(len(words) * 1.25))


def fetch_url(url: str, timeout: int = 45) -> requests.Response:
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    response.raise_for_status()
    return response


def load_web_source(source: Source) -> list[Document]:
    response = fetch_url(source.url)
    response.encoding = response.apparent_encoding or response.encoding

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "form", "header", "footer", "nav", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    title = soup.find("h1")
    title_text = normalize_text(title.get_text(" ")) if title else source.title
    text = normalize_text(main.get_text("\n"))

    if title_text and not text.lower().startswith(title_text.lower()):
        text = f"{title_text}\n\n{text}"

    return [
        Document(
            page_content=text,
            metadata={
                "source_id": source.id,
                "title": source.title,
                "url": source.url,
                "doc_type": source.type,
                "language": source.language,
                "category": source.category,
            },
        )
    ]


def load_pdf_source(source: Source, raw_dir: Path, refresh: bool = False) -> list[Document]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = raw_dir / f"{source.id}.pdf"

    if refresh or not pdf_path.exists():
        response = fetch_url(source.url)
        pdf_path.write_bytes(response.content)

    reader = PdfReader(io.BytesIO(pdf_path.read_bytes()))
    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = normalize_text(page.extract_text() or "")
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source_id": source.id,
                    "title": source.title,
                    "url": source.url,
                    "doc_type": source.type,
                    "language": source.language,
                    "category": source.category,
                    "page": page_number,
                },
            )
        )
    return documents


def load_source(source: Source, raw_dir: Path, refresh: bool = False) -> list[Document]:
    if source.type == "web":
        return load_web_source(source)
    if source.type == "pdf":
        return load_pdf_source(source, raw_dir=raw_dir, refresh=refresh)
    raise ValueError(f"Unsupported source type: {source.type}")


def chunk_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=approx_token_count,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
    return chunks


def build_embeddings(model_name: str, device: str | None = None) -> HuggingFaceEmbeddings:
    model_kwargs = {"device": device} if device else {}
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs={"normalize_embeddings": True},
    )


def write_manifest(index_dir: Path, sources: list[Source], source_counts: dict[str, int], chunk_count: int) -> None:
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_count": len(sources),
        "chunk_count": chunk_count,
        "sources": [
            {
                "id": source.id,
                "title": source.title,
                "url": source.url,
                "type": source.type,
                "language": source.language,
                "category": source.category,
                "documents_loaded": source_counts.get(source.id, 0),
            }
            for source in sources
        ],
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build_index(
    sources_path: Path,
    index_dir: Path,
    raw_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    refresh: bool,
    min_sources: int,
) -> None:
    cfg = get_config()
    sources = load_sources(sources_path)

    all_documents: list[Document] = []
    source_counts: dict[str, int] = {}
    failures: list[str] = []

    for source in sources:
        try:
            documents = load_source(source, raw_dir=raw_dir, refresh=refresh)
            documents = [doc for doc in documents if normalize_text(doc.page_content)]
            source_counts[source.id] = len(documents)
            all_documents.extend(documents)
            print(f"loaded {source.id}: {len(documents)} document(s)")
        except Exception as exc:
            failures.append(f"{source.id}: {exc}")
            print(f"failed {source.id}: {exc}")

    loaded_sources = sum(1 for count in source_counts.values() if count > 0)
    if loaded_sources < min_sources:
        details = "\n".join(failures) if failures else "No detailed failures."
        raise RuntimeError(f"Only {loaded_sources} sources loaded; expected at least {min_sources}.\n{details}")

    chunks = chunk_documents(all_documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise RuntimeError("No chunks were created from the loaded documents.")

    embeddings = build_embeddings(cfg.embedding_model, cfg.embedding_device)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    write_manifest(index_dir, sources=sources, source_counts=source_counts, chunk_count=len(chunks))

    print(f"saved FAISS index: {index_dir}")
    print(f"sources loaded: {loaded_sources}/{len(sources)}")
    print(f"chunks indexed: {len(chunks)}")
    if failures:
        print("source failures:")
        for failure in failures:
            print(f"- {failure}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the MedipolBot FAISS index.")
    parser.add_argument("--sources", default="data/sources.yaml", type=Path)
    parser.add_argument("--index-dir", default="data/index", type=Path)
    parser.add_argument("--raw-dir", default="data/raw", type=Path)
    parser.add_argument("--chunk-size", default=512, type=int)
    parser.add_argument("--chunk-overlap", default=64, type=int)
    parser.add_argument("--refresh", action="store_true", help="Re-download cached PDF sources.")
    parser.add_argument("--min-sources", default=5, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_index(
        sources_path=args.sources,
        index_dir=args.index_dir,
        raw_dir=args.raw_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        refresh=args.refresh,
        min_sources=args.min_sources,
    )


if __name__ == "__main__":
    main()
