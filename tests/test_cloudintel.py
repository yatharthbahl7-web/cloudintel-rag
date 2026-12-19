import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from cloudintel_rag import FALLBACK, answer_from_chunks, make_chain, validate_answer
from cloudintel_retrieval import mmr_rerank
from cloudintel_store import Search, open_collection, retrieve
from scripts.build_index import clean


def chunk(n, vec=(1, 0)):
    return {"chunk_id": str(n), "similarity": 1/n, "embedding": np.array(vec),
            "content": f"Evidence {n}", "metadata": {"title": "Overview", "source": "https://example.org",
                                                     "page_number": n, "category": "whitepaper"}}


class PipelineTests(unittest.TestCase):
    def test_provider_reference_formats(self):
        chunks = [chunk(1), chunk(2)]
        result = validate_answer("A【2†L1-L7】 B【1】 C [1, 2].", chunks)
        self.assertEqual(result["answer"], "A[2] B[1] C [1][2].")
        self.assertEqual([s["excerpt"] for s in result["sources"]], ["Evidence 1", "Evidence 2"])

    def test_invalid_and_mixed_references_fail_closed(self):
        for text in ["uncited", "bad [0]", "bad [2]", "mixed [1] 【9】", "mixed [1] 【foo】", "bad [1-3]"]:
            with self.subTest(text=text):
                self.assertEqual(validate_answer(text,[chunk(1)])["status"], "invalid_citations")
        self.assertEqual(validate_answer(FALLBACK,[chunk(1)])["status"], "model_abstained")
        self.assertEqual(validate_answer("cut off [1]",[chunk(1)],"length")["status"], "truncated")

    def test_empty_retrieval_skips_generation(self):
        model = Mock()
        self.assertEqual(answer_from_chunks("question", [], model)["status"], "no_evidence")
        model.invoke.assert_not_called()

    def test_context_and_source_use_same_order(self):
        model = Mock()
        model.invoke.return_value = SimpleNamespace(content="Answer [2]",response_metadata={"finish_reason":"stop"})
        result = answer_from_chunks("question",[chunk(1),chunk(2)],model)
        self.assertIn("[2] Overview\nEvidence 2",model.invoke.call_args.args[0]["context"])
        self.assertEqual(result["sources"][0]["page"],2)

    def test_mmr_endpoints_and_empty(self):
        rows=[chunk(1),chunk(2),chunk(3,(0,1))]
        self.assertEqual(mmr_rerank(rows,2,0),[rows[0],rows[2]])
        self.assertEqual(mmr_rerank(rows,3,1),rows)
        self.assertEqual(mmr_rerank([],5),[])

    def test_filtered_search_and_threshold(self):
        store,encoder=Mock(),Mock()
        store.count.return_value=2
        encoder.embed_query.return_value=[1,0]
        store.query.return_value={"ids":[["a","b"]],"documents":[["x","y"]],"metadatas":[[{},{}]],
                                  "distances":[[0,2]],"embeddings":[np.eye(2)]}
        hits,_=retrieve("query",store,encoder,Search(strategy="similarity",category="tutorial"))
        self.assertEqual([r["chunk_id"] for r in hits],["a"])
        self.assertEqual(store.query.call_args.kwargs["where"],{"category":"tutorial"})

    def test_missing_configuration(self):
        with self.assertRaisesRegex(ValueError,"GROQ_API_KEY"):
            make_chain(None)
        with tempfile.TemporaryDirectory() as temp:
            missing=Path(temp)/"missing"
            with self.assertRaises(FileNotFoundError):
                open_collection(missing)
            self.assertFalse(missing.exists())

    def test_source_cleaning(self):
        self.assertEqual(clean("Sign in\n one\xa0  two\n\n\n next \n",website=True),"one two")
