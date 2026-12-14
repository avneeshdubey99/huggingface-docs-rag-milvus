"""Offline tests: real HuggingFace-docs sample, a tiny stand-in embedder, real Milvus Lite.

Run:  pytest -q tests/
The stand-in embedder (hashed bag of words) lets the whole pipeline run without
downloading BGE; the real model is exercised in the notebook.
"""
import json
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rag_core as rc  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


class HashEmbedder:
    """Deterministic 384-d bag-of-words embedder with the SentenceTransformer encode() API."""

    dim = 384

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True,
               show_progress_bar=False, batch_size=32):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9_]+", t.lower()):
                out[i, hash(w) % self.dim] += 1.0
        if normalize_embeddings:
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out


class FakeGenerator:
    tokenizer = None

    def __init__(self, reply="Use `load_dataset` [1]."):
        self.reply, self.prompts = reply, []

    def __call__(self, prompt, **kwargs):
        self.prompts.append((prompt, kwargs))
        return [{"generated_text": " " + self.reply + " "}]


@pytest.fixture(scope="module")
def docs():
    with open(os.path.join(FIXTURES, "docs_sample.json")) as f:
        rows = json.load(f)
    return [{"doc_id": i, "text": rc.clean_text(r["text"]), "source": r["source"]}
            for i, r in enumerate(rows)]


# ---------------- chunking ----------------
def test_assignment_chunk_test():
    chunks = rc.chunk_document("A" * 2500, chunk_size=1000, chunk_overlap=200)
    assert 3 <= len(chunks) <= 5
    assert all(len(c) <= 1000 for c in chunks)


def test_exact_window_without_boundaries():
    text = "".join(chr(65 + i % 26) for i in range(2500))
    spans = rc.chunk_spans(text, 1000, 200, respect_boundaries=False)
    assert spans == [(0, 1000), (800, 1800), (1600, 2500)]
    for (s1, e1), (s2, _) in zip(spans, spans[1:]):
        assert e1 - s2 == 200  # exact overlap


@pytest.mark.parametrize("text,expected", [("", []), ("   \n ", []), ("short text", ["short text"])])
def test_edge_cases(text, expected):
    assert rc.chunk_document(text) == expected


def test_bad_params():
    with pytest.raises(ValueError):
        rc.chunk_document("x" * 50, chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        rc.chunk_document("x" * 50, chunk_size=0)


def test_boundary_chunks_on_real_docs(docs):
    for d in docs[:40]:
        spans = rc.chunk_spans(d["text"], 1000, 200)
        assert spans[0][0] == 0 and spans[-1][1] == len(d["text"])  # full coverage
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            assert e1 - s1 <= 1000
            assert s1 < s2 < e1  # overlaps and moves forward
            assert 150 <= e1 - s2 <= 200  # overlap close to target
        for s, e in spans[:-1]:  # non-final chunks end on whitespace when possible
            assert d["text"][e - 1].isspace() or d["text"][e - 1] in ".?!;," or e - s == 1000


def test_lineage_and_dedup(docs):
    chunks = rc.chunk_all_documents(docs, 1000, 200)
    ids = [c["chunk_id"] for c in chunks]
    assert ids == list(range(len(chunks)))
    by_doc = {d["doc_id"]: d for d in docs}
    for c in chunks[:300]:
        assert by_doc[c["doc_id"]]["text"][c["start_char"]:c["end_char"]] == c["text"]
        assert c["source"] == by_doc[c["doc_id"]]["source"]
    norm = [" ".join(c["text"].split()) for c in chunks]
    assert len(norm) == len(set(norm))


def test_clean_text_removes_license_header():
    raw = "!--Copyright 2023 The HuggingFace Team.\nLicensed...\n-->\n\n\n\n# Title\nBody"
    assert rc.clean_text(raw) == "# Title\nBody"


# ---------------- embeddings ----------------
def test_embeddings_order_and_norm():
    texts = ["Hello world", "This is a much longer sentence about tokenizers", "RAG is cool"]
    emb = rc.generate_embeddings(texts, HashEmbedder(), batch_size=2, show_progress=False)
    assert len(emb) == 3 and len(emb[0]) == 384
    ref = HashEmbedder().encode(texts)
    assert np.allclose(np.array(emb), ref, atol=1e-6)  # original order restored
    assert np.allclose(np.linalg.norm(np.array(emb), axis=1), 1.0, atol=1e-5)


# ---------------- Milvus + retrieval + generation ----------------
@pytest.fixture(scope="module")
def index(tmp_path_factory, docs):
    from pymilvus import MilvusClient

    cfg = rc.RAGConfig(milvus_uri=str(tmp_path_factory.mktemp("db") / "t.db"),
                       collection_name="test_docs", query_instruction="", insert_batch_size=100)
    client = MilvusClient(uri=cfg.milvus_uri)
    stats = rc.build_index(cfg, client, HashEmbedder(), documents=docs)
    return cfg, client, stats


def test_ingest_counts(index):
    cfg, client, stats = index
    assert stats["rows"] == rc.collection_count(client, cfg.collection_name) > 100


def test_idempotent_reingest(index, docs):
    cfg, client, _ = index
    again = rc.build_index(cfg, client, HashEmbedder(), documents=docs)
    assert again["skipped"] is True


def test_insert_validates_lengths(index):
    cfg, client, _ = index
    with pytest.raises(ValueError):
        rc.insert_data_to_milvus(client, cfg.collection_name, [{"chunk_id": 1, "text": "a", "source": "s"}], [])


def test_retrieval_finds_ssh_doc(index):
    cfg, client, _ = index
    res = rc.retrieve_documents("How do I add an SSH key to access huggingface.co with git?",
                                client, cfg.collection_name, HashEmbedder(), top_k=3)
    assert len(res) == 3
    assert {"text", "source", "score"} <= set(res[0])
    assert any("security-git-ssh" in r["source"] for r in res)
    assert res[0]["score"] >= res[-1]["score"]


def test_generation_and_guardrail(index):
    cfg, client, _ = index
    gen = FakeGenerator()
    docs, _ = rc.retrieve("How do I add an SSH key for git?", cfg, client, HashEmbedder())
    cfg_low = rc.RAGConfig(min_dense_score=0.0)
    out = rc.generate_answer("How do I add an SSH key?", docs, gen, cfg=cfg_low)
    assert out["answer"] == "Use `load_dataset` [1]." and not out["refused"]
    prompt, kwargs = gen.prompts[-1]
    assert "[1] (source:" in prompt and rc.REFUSAL in prompt
    assert kwargs["do_sample"] is False and kwargs["return_full_text"] is False

    cfg_high = rc.RAGConfig(min_dense_score=0.99)
    blocked = rc.generate_answer("banana bread recipe", docs, gen, cfg=cfg_high)
    assert blocked["guardrail_triggered"] and blocked["answer"] == rc.REFUSAL
    assert rc.generate_answer("x", [], gen, cfg=cfg_low)["refused"]


def test_refusal_detection():
    assert rc.is_refusal("I don’t have enough information to answer this question.")
    assert not rc.is_refusal("Use the Trainer class [1].")


def test_retrieval_eval_metrics(index):
    cfg, client, _ = index
    with open(os.path.join(FIXTURES, "qa_eval.json")) as f:
        qa = json.load(f)
    sources = rc.indexed_sources(client, cfg.collection_name, batch_size=100)
    assert len(sources) == 100
    qs = [q for q in qa if q["source_doc"] in sources]
    assert qs, "fixture should contain answerable questions"
    fn = lambda q: rc.retrieve_documents(q, client, cfg.collection_name, HashEmbedder(), 5)
    rep = rc.evaluate_retrieval(qs, fn)
    assert 0 <= rep["hit@1"] <= rep["hit@3"] <= rep["hit@5"] <= 1
    assert rep["n_questions"] == len(qs)


def test_diagnose_labels():
    base = {"refused": False, "retrieval_hit": True}
    assert rc.diagnose({**base, "answer_relevance": 0.9, "hallucination": 0.1}) == "ok"
    assert rc.diagnose({**base, "answer_relevance": 0.9, "hallucination": 0.9}).startswith("generation")
    assert rc.diagnose({**base, "retrieval_hit": False, "answer_relevance": 0.8,
                        "hallucination": 0.9}).startswith("retrieval miss")
    assert rc.diagnose({"refused": True, "retrieval_hit": True, "answer_relevance": 0.0,
                        "hallucination": 0.0}).startswith("false refusal")


def test_hf_judge_parses_with_opik(monkeypatch):
    """Opik's metric must accept our custom judge's output format."""
    from opik.evaluation.metrics import Hallucination
    from opik.evaluation.models import OpikBaseModel

    class Stub(OpikBaseModel):
        def generate_string(self, input, response_format=None, **k):
            return '{"score": 0.0, "reason": ["supported"]}'

        def generate_provider_response(self, messages, **k):
            return self.generate_string("")

        def generate_chat_completion(self, messages, response_format=None, **k):
            return {"role": "assistant", "content": self.generate_string("")}

    m = Hallucination(model=Stub("stub"), track=False)
    assert m.score(input="q", output="a", context=["c"]).value == 0.0


# ---------------- fixes from the first full Colab run ----------------
class ProbReranker:
    """Like sentence-transformers >= 3: predict() already returns sigmoid probabilities."""
    def __init__(self, probs): self.probs = probs
    def predict(self, pairs, **k): return np.array(self.probs[:len(pairs)], dtype="float32")


class LogitReranker(ProbReranker):
    """Like older versions: predict() returns raw logits."""


def test_rerank_does_not_double_sigmoid():
    docs = [{"text": "a", "source": "s1", "score": 0.8}, {"text": "b", "source": "s2", "score": 0.7}]
    out = rc.rerank("q", [dict(d) for d in docs], ProbReranker([0.0002, 0.99]), 2)
    assert out[0]["rerank_score"] == pytest.approx(0.99, abs=1e-6)
    assert out[1]["rerank_score"] == pytest.approx(0.0002, abs=1e-6)  # not squeezed to 0.5
    out = rc.rerank("q", [dict(d) for d in docs], LogitReranker([-8.0, 3.0]), 2)
    assert out[0]["rerank_score"] == pytest.approx(1 / (1 + np.exp(-3.0)))


@pytest.mark.parametrize("cos,rr,ok", [(0.80, 0.90, True), (0.60, 0.99, False),
                                        (0.70, 0.20, False), (0.70, 0.50, True)])
def test_guardrail_needs_both_signals(cos, rr, ok):
    docs = [{"text": "x", "source": "s", "score": cos, "rerank_score": rr}]
    assert rc.passes_guardrail(docs, rc.RAGConfig()) is ok


def test_guardrail_calibration_from_first_run():
    """Scores observed in the first full run (re-rank values recovered from the double sigmoid)."""
    cfg = rc.RAGConfig()
    out_of_scope = [(0.614, 0.0002), (0.605, 0.004), (0.693, 0.21), (0.640, 0.22), (0.520, 0.91), (0.632, 0.99)]
    in_scope_min = (0.711, 0.47)
    for cos, rr in out_of_scope:
        assert not rc.passes_guardrail([{"text": "", "source": "", "score": cos, "rerank_score": rr}], cfg)
    assert rc.passes_guardrail([{"text": "", "source": "", "score": in_scope_min[0],
                                 "rerank_score": in_scope_min[1]}], cfg)


def test_paraphrased_refusals_detected():
    assert rc.is_refusal("The provided context does not contain specific instructions on how to file")
    assert rc.is_refusal("I cannot answer this from the passages.")
    assert not rc.is_refusal("Gradio is used to build ML demos [1].")


def test_token_cap_splits_dense_chunks(docs):
    count = lambda t: len(t.split()) * 3  # pretend tokens = 3 per word: forces re-splitting
    chunks = rc.chunk_all_documents(docs[:30], 1000, 200, count_tokens=count, max_tokens=200)
    by_doc = {d["doc_id"]: d for d in docs}
    assert all(count(c["text"]) <= 200 or len(c["text"]) < 50 for c in chunks)
    for c in chunks:  # lineage still exact after re-splitting
        assert by_doc[c["doc_id"]]["text"][c["start_char"]:c["end_char"]] == c["text"]
    assert len(chunks) > len(rc.chunk_all_documents(docs[:30], 1000, 200))


def test_repair_json_escapes():
    bad = '{"score": 0.0, "reason": ["uses C:\\path and \\d+ regex", "line\\nbreak", "q\\"uote", "back\\\\slash"]}'
    fixed = rc.repair_json_escapes(bad)
    data = json.loads(fixed)
    assert data["reason"][0] == "uses C:\\path and \\d+ regex"
    assert data["reason"][1] == "line\nbreak" and data["reason"][2] == 'q"uote'
    assert data["reason"][3] == "back\\slash"
    with pytest.raises(json.JSONDecodeError):
        json.loads(bad)


def test_held_out_set_is_separate():
    assert not set(rc.HELD_OUT_OUT_OF_SCOPE) & set(rc.OUT_OF_SCOPE_QUESTIONS)
