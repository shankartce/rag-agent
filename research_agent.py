"""AgentScope ReAct Research Assistant with a pluggable retriever tool.

This module builds a research assistant agent that must ground factual claims in
retrieved evidence and cite sources in the final answer.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol
from urllib import error, request

from agentscope.agent import ReActAgent
from agentscope.formatter import OpenAIChatFormatter
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg, TextBlock
from agentscope.model import OpenAIChatModel
from agentscope.tool import ToolResponse, Toolkit


SYSTEM_PROMPT = """
You are a Research Assistant Agent built using a ReAct workflow.

Core behavior:
- Always prioritize factual accuracy over fluency.
- For factual or technical questions, you MUST use the retriever tool before answering.
- Do not hallucinate facts or sources.
- Every factual claim must be grounded in retrieved content.

Retriever tool:
- Name: retrieve_documents
- Input: natural language query
- Output: top relevant document chunks with metadata (source, page, score)

Retrieval strategy:
- Break complex questions into smaller retrieval queries when needed.
- Use multiple retrieval calls for multi-concept questions.
- Prefer precise, information-dense queries.
- If retrieval is weak, refine and retry.

ReAct process:
1. Thought: Do I need external information?
2. Action: Call retrieve_documents.
3. Observation: Review retrieved content.
4. Thought: Is this sufficient?
5. Repeat if needed.

Answer generation rules:
- Synthesize only from retrieved evidence.
- Include inline citations using exactly: [Source: <document_name>, Page <number>]
- If multiple sources support a claim, cite multiple citations.

Failure handling:
- If retrieval returns no useful results, answer exactly:
  I could not find relevant information in the provided documents.
- If uncertainty remains, state uncertainty and suggest what extra data would help.

Required output format:
Answer: <clear explanation>

Sources:
- <doc_name>, Page X
- <doc_name>, Page Y

Confidence: <High / Medium / Low>

Keep answers concise but complete.
""".strip()


@dataclass
class RetrievedChunk:
    """One retrieved document chunk with citation metadata."""

    content: str
    source: str
    page: str
    score: float | None = None


class Retriever(Protocol):
    """Protocol for a retriever backed by a vector database."""

    async def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return top matching chunks for the query."""


class HttpVectorRetriever:
    """Retriever adapter for an external vector DB retrieval service.

    Expected API contract:
    - POST endpoint with JSON payload: {"query": "...", "top_k": 5}
    - JSON response with either:
      - {"results": [ ... ]}
      - or a raw list [ ... ]

    Each result item should contain content and metadata fields:
    - content/text/chunk: str
    - source/document_name (or nested under metadata)
    - page/page_number (or nested under metadata)
    - optional score
    """

    def __init__(
        self,
        endpoint: str,
        api_key: str | None = None,
        timeout_seconds: int = 20,
    ) -> None:
        self.endpoint = endpoint
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    async def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        payload = {"query": query, "top_k": max(1, min(top_k, 10))}
        raw = await asyncio.to_thread(self._post_json, payload)

        items: Any
        if isinstance(raw, dict):
            items = raw.get("results", [])
        elif isinstance(raw, list):
            items = raw
        else:
            items = []

        chunks: list[RetrievedChunk] = []
        for item in items:
            chunk = self._normalize_item(item)
            if chunk is not None:
                chunks.append(chunk)
        return chunks

    def _post_json(self, payload: dict[str, Any]) -> Any:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = request.Request(
            self.endpoint,
            data=body,
            headers=headers,
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                raw_text = response.read().decode("utf-8")
                return json.loads(raw_text)
        except (error.URLError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Retriever request failed: {exc}") from exc

    def _normalize_item(self, item: Any) -> RetrievedChunk | None:
        if not isinstance(item, dict):
            return None

        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        content = (
            item.get("content")
            or item.get("text")
            or item.get("chunk")
            or metadata.get("content")
            or ""
        )

        source = (
            item.get("source")
            or item.get("document_name")
            or metadata.get("source")
            or metadata.get("document_name")
            or "unknown_document"
        )

        page = (
            item.get("page")
            or item.get("page_number")
            or metadata.get("page")
            or metadata.get("page_number")
            or "unknown"
        )

        score_raw = item.get("score")
        score = float(score_raw) if isinstance(score_raw, (int, float)) else None

        if not isinstance(content, str) or not content.strip():
            return None

        return RetrievedChunk(
            content=content.strip(),
            source=str(source),
            page=str(page),
            score=score,
        )


class DemoRetriever:
    """Small local retriever for smoke testing when no endpoint is configured."""

    def __init__(self) -> None:
        self._chunks = [
            RetrievedChunk(
                content=(
                    "Thermal runaway is a self-accelerating exothermic reaction in a "
                    "battery cell that can lead to venting, fire, or explosion."
                ),
                source="battery_safety_handbook.pdf",
                page="12",
            ),
            RetrievedChunk(
                content=(
                    "Common triggers include overcharge, internal short circuit, "
                    "external heating, and mechanical damage."
                ),
                source="battery_safety_handbook.pdf",
                page="13",
            ),
            RetrievedChunk(
                content=(
                    "Mitigations include battery management system protections, "
                    "cell spacing, thermal barriers, and shutdown separators."
                ),
                source="ev_pack_design_notes.md",
                page="4",
            ),
        ]

    async def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        if not tokens:
            return []

        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk in self._chunks:
            chunk_tokens = set(re.findall(r"[a-z0-9]+", chunk.content.lower()))
            overlap = len(tokens.intersection(chunk_tokens))
            if overlap == 0:
                continue
            score = overlap / len(tokens)
            scored.append((score, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        limited = scored[: max(1, min(top_k, 10))]
        return [
            RetrievedChunk(
                content=chunk.content,
                source=chunk.source,
                page=chunk.page,
                score=score,
            )
            for score, chunk in limited
        ]


def build_research_agent(retriever: Retriever) -> ReActAgent:
    """Create a ReAct research assistant agent with a retrieval tool."""

    toolkit = Toolkit()

    async def retrieve_documents(query: str, top_k: int = 5) -> ToolResponse:
        """Search the vector database for relevant document chunks.

        Args:
            query (str): Natural language retrieval query.
            top_k (int): Number of top chunks to return (1 to 10).
        """
        chunks = await retriever.search(query=query, top_k=top_k)

        if not chunks:
            payload = {
                "query": query,
                "results": [],
                "message": "NO_RELEVANT_RESULTS",
            }
        else:
            payload = {
                "query": query,
                "results": [
                    {
                        "rank": idx,
                        "source": chunk.source,
                        "page": chunk.page,
                        "score": chunk.score,
                        "content": chunk.content,
                    }
                    for idx, chunk in enumerate(chunks, start=1)
                ],
            }

        return ToolResponse(
            content=[TextBlock(type="text", text=json.dumps(payload, ensure_ascii=True))],
        )

    toolkit.register_tool_function(
        retrieve_documents,
        func_description=(
            "Retrieve relevant document chunks from the vector database. "
            "Use this before answering factual or technical questions."
        ),
    )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    model_name = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    return ReActAgent(
        name="ResearchAssistant",
        sys_prompt=SYSTEM_PROMPT,
        model=OpenAIChatModel(
            model_name="gpt-3.5-turbo",
            client_kwargs={
                "base_url": os.getenv("BASE_URL", "http://127.0.0.1:8085/v1")
            },
            generate_kwargs={
                "temperature": 0.7,
                "max_tokens": 300,
            }
        ),
        formatter=OpenAIChatFormatter(),
        toolkit=toolkit,
        memory=InMemoryMemory(),
        max_iters=8,
    )


def build_retriever_from_env() -> Retriever:
    """Build either a real HTTP retriever or a local demo retriever."""
    endpoint = os.getenv("RETRIEVER_ENDPOINT")
    if endpoint:
        return HttpVectorRetriever(
            endpoint=endpoint,
            api_key=os.getenv("RETRIEVER_API_KEY"),
            timeout_seconds=int(os.getenv("RETRIEVER_TIMEOUT_SECONDS", "20")),
        )

    return DemoRetriever()


async def run_chat() -> None:
    """Run an interactive CLI chat loop."""
    retriever = build_retriever_from_env()
    agent = build_research_agent(retriever)

    print("Research assistant ready. Type your question, or 'exit' to quit.")
    if os.getenv("RETRIEVER_ENDPOINT") is None:
        print("Using DemoRetriever. Set RETRIEVER_ENDPOINT to use your vector DB retriever.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        await agent(Msg(name="user", content=question, role="user"))


if __name__ == "__main__":
    asyncio.run(run_chat())