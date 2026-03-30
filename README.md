# rag-agent

RAG research assistant built with AgentScope ReAct.

## What this implements

- ReAct-style research assistant using `ReActAgent`.
- A retrieval tool named `retrieve_documents` registered in `Toolkit`.
- Strict system prompt rules for:
	- retrieval-first behavior for factual/technical questions,
	- grounded claims only,
	- inline citations in this format: `[Source: <document_name>, Page <number>]`,
	- failure handling when retrieval is insufficient,
	- fixed output structure with `Answer`, `Sources`, and `Confidence`.
- Pluggable retriever adapter (`HttpVectorRetriever`) for your vector DB service.
- `DemoRetriever` fallback for local smoke testing.

## Files

- `research_agent.py`: main implementation.
- `requirements.txt`: dependencies.

## Setup

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set required model env vars:

```bash
export OPENAI_API_KEY="your-openai-api-key"
export OPENAI_MODEL="gpt-4.1-mini"
```

4. Set retriever endpoint env vars for your vector DB service:

```bash
export RETRIEVER_ENDPOINT="https://your-retriever-service/search"
export RETRIEVER_API_KEY="optional-retriever-key"
export RETRIEVER_TIMEOUT_SECONDS="20"
```

If `RETRIEVER_ENDPOINT` is not set, the app uses a built-in demo retriever.

## Run

```bash
python research_agent.py
```

Type a question at the prompt. Type `exit` to quit.

## Retriever API Contract

The HTTP retriever adapter sends:

```json
{
	"query": "battery thermal runaway causes",
	"top_k": 5
}
```

It expects either:

- `{ "results": [ ... ] }`, or
- a raw list `[ ... ]`

Each result item should include:

- content text: `content` or `text` or `chunk`
- source metadata: `source` or `document_name` (or in `metadata`)
- page metadata: `page` or `page_number` (or in `metadata`)
- optional `score`

Example result item:

```json
{
	"content": "Thermal runaway can be triggered by overcharge...",
	"source": "battery_safety_handbook.pdf",
	"page": 13,
	"score": 0.88
}
```

