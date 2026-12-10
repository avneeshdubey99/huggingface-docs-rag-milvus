# HuggingFace Docs RAG (Milvus)

Support engineers spend hours searching scattered docs. This project answers
HuggingFace workflow questions with a retrieval-augmented pipeline that cites
the docs and refuses when they don't hold the answer.

## How it works
1. **Chunk:** sliding window of 1000 chars with 200 overlap, each chunk tagged with its source page.
2. **Embed:** `bge-small-en-v1.5`, batched and L2-normalised.
3. **Store and search:** Milvus with the inner-product (IP) metric, top_k retrieval.
4. **Re-rank:** `bge-reranker-base` on the top 20 hits.
5. **Guardrail:** if the best re-rank score is too low, it answers "insufficient information".
6. **Generate:** Qwen2.5-1.5B-Instruct, with a prompt grounded only in the retrieved passages.

## Results (dataset: m-ric/huggingface_doc)
| Metric | Value |
|---|---|
| Hit@5 / MRR@5 | 0.923 / 0.840 |
| Opik AnswerRelevance | 0.83 |
| Opik Hallucination | 0.20 |
| Latency (mean / p95) | 1.8 s / 3.3 s |
| False refusals on real questions | 0 of 65 |

## Quick start
```bash
pip install -r requirements.txt
```
```python
from rag_core import *  # see the notebook for a full walkthrough
```

## Roadmap
- [x] Core pipeline
- [ ] Unit tests and CI
- [ ] Evaluation notebook
- [ ] Gradio demo
