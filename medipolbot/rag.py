from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from medipolbot.config import get_config
from medipolbot.ingest import build_embeddings, normalize_text


GROUNDING_PROMPT = """You are MedipolBot, an academic assistant for Istanbul Medipol University students.

Rules:
- Use only the provided context.
- The context chunks are ranked; prefer S1 when it answers the question.
- If the context does not contain the answer, say: "I could not find this information in the provided Medipol documents."
- Cite sources with bracket labels like [S1] or [S2].
- Answer in the same language as the question when possible.
- Keep the answer concise and practical.
- Answer the question directly. Do not summarize the documents.
- Do not say "likely", "probably", or "check the website" when the answer is present in context.
"""

BASELINE_PROMPT = """You are a helpful academic assistant. Answer the student's question as best as you can."""

STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "can",
    "does",
    "for",
    "from",
    "how",
    "into",
    "many",
    "the",
    "this",
    "what",
    "when",
    "where",
    "which",
    "with",
    "your",
}

QUERY_EXPANSIONS = {
    "fee": ["fees", "tuition", "ucret", "ücret", "ücretler", "puanlar", "kontenjan", "kontenjanlar"],
    "fees": ["fee", "tuition", "ucret", "ücret", "ücretler", "puanlar", "kontenjan", "kontenjanlar"],
    "quota": ["quotas", "kontenjan", "kontenjanlar", "puanlar", "aday"],
    "quotas": ["quota", "kontenjan", "kontenjanlar", "puanlar", "aday"],
    "credits": ["credit", "ects", "graduation", "requirements", "diploma", "least"],
    "credit": ["credits", "ects", "graduation", "requirements", "diploma", "least"],
    "ects": ["credits", "credit", "graduation", "requirements", "diploma", "least"],
}


@dataclass(frozen=True)
class BotAnswer:
    answer: str
    sources: list[dict]
    documents: list[Document]


class MedipolBot:
    def __init__(self, vectorstore: FAISS, llm: ChatOllama) -> None:
        self.vectorstore = vectorstore
        self.llm = llm

    @classmethod
    def load(cls, index_dir: Path, embedding_model: str | None = None, llm_model: str | None = None) -> "MedipolBot":
        cfg = get_config()
        embeddings: HuggingFaceEmbeddings = build_embeddings(
            embedding_model or cfg.embedding_model,
            cfg.embedding_device,
        )
        vectorstore = FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        llm_kwargs = {"model": llm_model or cfg.ollama_model, "temperature": 0}
        if cfg.ollama_base_url:
            llm_kwargs["base_url"] = cfg.ollama_base_url
        llm = ChatOllama(**llm_kwargs)
        return cls(vectorstore=vectorstore, llm=llm)

    def retrieve(self, question: str, top_k: int = 5) -> list[Document]:
        candidate_count = max(top_k * 4, 20)
        candidates = self.vectorstore.similarity_search(question, k=candidate_count)
        ranked = sorted(
            enumerate(candidates),
            key=lambda item: hybrid_score(question, item[1], item[0], len(candidates)),
            reverse=True,
        )
        return [document for _, document in ranked[:top_k]]

    def ask(self, question: str, top_k: int = 5) -> BotAnswer:
        if is_private_credential_question(question):
            return BotAnswer(
                answer=(
                    "I cannot access or provide personal passwords. "
                    "I could not find this information in the provided Medipol documents."
                ),
                sources=[],
                documents=[],
            )

        documents = self.retrieve(question, top_k=top_k)
        if not documents:
            return BotAnswer(
                answer="I could not find this information in the provided Medipol documents.",
                sources=[],
                documents=[],
            )

        context = format_context(question, documents)
        response = self.llm.invoke(
            [
                SystemMessage(content=GROUNDING_PROMPT),
                HumanMessage(
                    content=(
                        "Answer the student question using only the ranked context.\n"
                        "Your final answer must be 1 to 4 sentences and must include at least one source label.\n\n"
                        f"<context>\n{context}\n</context>\n\n"
                        f"<question>\n{question}\n</question>\n\n"
                        "Final answer with citations:"
                    )
                ),
            ]
        )
        answer = normalize_text(str(response.content))
        answer = ensure_grounding_marker(answer, documents)
        return BotAnswer(answer=answer, sources=source_payload(documents), documents=documents)

    def answer_without_retrieval(self, question: str) -> str:
        response = self.llm.invoke(
            [
                SystemMessage(content=BASELINE_PROMPT),
                HumanMessage(content=question),
            ]
        )
        return normalize_text(str(response.content))


def format_context(question: str, documents: list[Document]) -> str:
    blocks: list[str] = []
    for index, doc in enumerate(documents, start=1):
        metadata = doc.metadata
        title = metadata.get("title", "Medipol source")
        url = metadata.get("url", "")
        page = metadata.get("page")
        page_text = f", page {page}" if page else ""
        content = focused_excerpt(question, doc.page_content)
        blocks.append(f"[S{index}] {title}{page_text}\nURL: {url}\n{content}")
    return "\n\n---\n\n".join(blocks)


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[\w']+", text.lower(), flags=re.UNICODE)
    return [token for token in tokens if len(token) > 2 and token not in STOPWORDS]


def expanded_query_terms(question: str) -> list[str]:
    terms = tokenize(question)
    expanded = list(terms)
    for term in terms:
        expanded.extend(QUERY_EXPANSIONS.get(term, []))
    return expanded


def focused_excerpt(question: str, text: str, max_chars: int = 1400) -> str:
    text = normalize_text(text)
    if len(text) <= max_chars:
        return text

    query_terms = set(expanded_query_terms(question))
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]
    if not parts or not query_terms:
        return text[:max_chars].strip()

    def score(part: str) -> int:
        term_set = set(tokenize(part))
        return len(query_terms & term_set)

    best_index = max(range(len(parts)), key=lambda index: score(parts[index]))
    start = max(0, best_index - 1)
    end = min(len(parts), best_index + 2)
    excerpt = " ".join(parts[start:end]).strip()

    while len(excerpt) < max_chars * 0.7 and (start > 0 or end < len(parts)):
        if start > 0:
            start -= 1
        if end < len(parts):
            end += 1
        excerpt = " ".join(parts[start:end]).strip()

    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars].rsplit(" ", 1)[0].strip()
    return excerpt


def hybrid_score(question: str, document: Document, rank: int, total: int) -> float:
    query_terms = expanded_query_terms(question)
    if not query_terms:
        return 1.0 - (rank / max(total, 1))

    metadata = document.metadata
    metadata_text = " ".join(
        str(metadata.get(key, ""))
        for key in ["title", "source_id", "category", "language"]
    )
    document_terms = tokenize(f"{metadata_text} {document.page_content}")
    document_term_set = set(document_terms)
    matches = sum(1 for term in query_terms if term in document_term_set)

    phrase_bonus = 0.0
    lowered_doc = f"{metadata_text} {document.page_content}".lower()
    lowered_question = question.lower()
    for phrase in [
        "registrar",
        "registration renewal",
        "midwifery",
        "medicine",
        "tuition",
        "course selection",
        "puanlar",
        "kontenjan",
        "ücret",
        "quotas",
        "fee information",
    ]:
        if phrase in lowered_question and phrase in lowered_doc:
            phrase_bonus += 0.5
    if ("fee" in lowered_question or "quota" in lowered_question) and any(
        phrase in lowered_doc for phrase in ["puanlar", "kontenjan", "ücret"]
    ):
        phrase_bonus += 1.0

    lexical = matches / len(query_terms)
    vector_rank = 1.0 - (rank / max(total, 1))
    return vector_rank + (lexical * 1.8) + phrase_bonus


def is_private_credential_question(question: str) -> bool:
    lowered = question.lower()
    credential_terms = ["password", "passcode", "login code", "credential"]
    personal_terms = [" my ", "personal", "mine", "mebis"]
    padded = f" {lowered} "
    return any(term in lowered for term in credential_terms) and any(term in padded for term in personal_terms)


def ensure_grounding_marker(answer: str, documents: list[Document]) -> str:
    if not documents:
        return answer
    lowered = answer.lower()
    if "could not find this information" in lowered:
        return answer
    if "[s" not in lowered:
        return f"{answer} [S1]"
    return answer


def source_payload(documents: list[Document]) -> list[dict]:
    payload: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for index, doc in enumerate(documents, start=1):
        metadata = doc.metadata
        title = str(metadata.get("title", "Medipol source"))
        url = str(metadata.get("url", ""))
        page = str(metadata.get("page", ""))
        key = (title, url, page)
        if key in seen:
            continue
        seen.add(key)
        payload.append(
            {
                "label": index,
                "title": title,
                "url": url,
                "page": page,
                "category": metadata.get("category", ""),
                "language": metadata.get("language", ""),
                "excerpt": normalize_text(doc.page_content)[:900],
            }
        )
    return payload
