from app.keyphrases import mine_candidates, extract
from app.rag import Document
from app.text import chunk_text, clean

TEXT = clean("""
Retrieval-augmented generation (RAG) grounds large language models in external documents.
A retriever first finds relevant passages using dense embeddings or sparse methods such as BM25.
The generator then conditions on those passages, which reduces hallucination and lets the model cite sources.
Hybrid search fuses dense and sparse rankings, often with reciprocal rank fusion.
Vector databases store the embeddings and support approximate nearest neighbour search at scale.
Evaluation of RAG systems measures faithfulness, answer relevance and context precision.
Chunking strategy matters: chunks that are too small lose context, chunks that are too large dilute relevance.
""")


def test_candidates_do_not_cross_stopwords_or_punctuation():
    keys = {c.key for c in mine_candidates(TEXT)}
    assert "retrieval-augmented generation" in keys
    assert "large language model" in keys  # lemmatised key
    assert not any(k.startswith("the ") or k.endswith(" and") for k in keys)


def test_chunking_covers_text():
    chunks = chunk_text(TEXT, target_words=30)
    assert len(chunks) > 1
    assert all(c.text for c in chunks)


def test_end_to_end_extraction_and_retrieval():
    doc = Document.build(TEXT)
    res = extract(TEXT, doc.doc_vec, top_n=8, diversity=0.5)
    phrases = [k["phrase"].lower() for k in res.keyphrases]
    assert len(phrases) == 8 and len(set(phrases)) == 8
    assert any("rag" in p or "retrieval" in p for p in phrases)
    hits = doc.search("how are dense and sparse results combined?", k=2)
    assert "fusion" in hits[0]["text"].lower() or "fuses" in hits[0]["text"].lower()
