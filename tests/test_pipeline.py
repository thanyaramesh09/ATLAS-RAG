import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from rag.config import Settings
from rag.api import app
from rag.store import Store
from rag.ingestion import load_document, fixed_split, recursive_split, semantic_split
from rag.models import AskRequest, Chunk, Hit
from rag.providers import Providers
from rag.retrieval import rrf
from rag.generation import generate, verify_claim

ROOT=Path(__file__).resolve().parents[1]

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.settings=replace(Settings(),data_dir=Path(self.temp.name),embedding_provider="local",llm_provider="local",vector_backend="sqlite",api_token="")
        self.store=Store(self.settings)
    def tearDown(self): self.temp.cleanup()

    def test_formats(self):
        self.assertEqual(load_document("test.md",b"# Heading\nContent")[0].heading,"Heading")
        self.assertEqual(load_document("test.txt",b"plain text")[0].text,"plain text")
        html=load_document("test.html",b"<h2>Policy</h2><script>hidden</script><p>Allowed</p>")
        self.assertEqual(html[0].heading,"Policy")
        self.assertNotIn("hidden",html[0].text)
        pdf=load_document("facilities.pdf",(ROOT/"sample_docs"/"facilities.pdf").read_bytes())
        self.assertEqual([x.page for x in pdf],[1,2])
        self.assertIn("14 days",pdf[1].text)

    def test_chunk_strategies(self):
        text=" ".join(["API quota rules apply to clients."]*50)
        for parts in (fixed_split(text,150,20),recursive_split(text,150,20),semantic_split(text,150,20,self.store.providers)):
            self.assertGreater(len(parts),1)
            self.assertTrue(all(0<len(p)<=150 for p in parts))

    def test_rrf_weight(self):
        dense=[("a",1),("b",.8)]
        sparse=[("b",10),("c",9)]
        self.assertEqual(rrf(dense,sparse,.7)[0][0],"b")
        self.assertEqual(rrf(dense,sparse,1)[0][0],"a")
        self.assertEqual(rrf(dense,sparse,0)[0][0],"b")
        self.assertNotIn("c",dict(rrf(dense,sparse,1)))

    def test_duplicate_and_reload(self):
        doc=b"# Leave\nAnnual leave is 20 days."
        result=self.store.update([("a.md",doc),("b.md",doc)],"recursive")
        self.assertEqual(result["duplicates_skipped"],1)
        self.assertEqual(result["chunks"],1)
        reload=Store(self.settings)
        self.assertEqual(len(reload.documents()),2)
        self.assertEqual(reload.chunks[0].strategy,"recursive")

    def test_atomic_failure_and_reindex(self):
        initial=self.store.update([("a.md",b"# API\nAPI tokens expire after 60 minutes.")])
        with self.assertRaises(ValueError):
            self.store.update([("b.exe",b"bad")])
        self.assertEqual(initial["generation"],self.store.generation)
        self.assertEqual(len(self.store.documents()),1)
        updated=self.store.update(strategy="semantic")
        self.assertNotEqual(updated["generation"],initial["generation"])
        self.assertEqual(self.store.chunks[0].strategy,"semantic")

    def test_ask_and_abstention(self):
        self.store.update([("a.md",b"# API\nAPI tokens expire after 60 minutes.")])
        for mode in ("hybrid","dense","sparse"):
            result=self.store.ask(AskRequest(question="When do API tokens expire?",mode=mode))
            self.assertIn("60 minutes",result["answer"])
            self.assertTrue(result["citation_checks"][0]["supported"])
        missing=self.store.ask(AskRequest(question="Who is the president of Venus?"))
        self.assertEqual(missing["status"],"insufficient_evidence")
        self.assertEqual(missing["confidence"]["composite"],0)

    def test_unsupported_claim_is_not_returned(self):
        providers=Providers(replace(self.settings,llm_provider="openai",api_key="sk-test-not-real"))
        hit=Hit(Chunk("a","policy.md","Leave",None,0,"recursive","Annual leave is 20 days.",[]),relevance=.9)
        def fake_chat(system,data):
            if "independent citation verifier" in system:
                return {"supported":False,"reason":"Source says 20 days, not 99."}
            return {"claims":[{"text":"Annual leave is 99 days.","citations":[1,99]}],"missing":""}
        with patch.object(providers,"json_chat",side_effect=fake_chat):
            result=generate("What is annual leave?",[hit],providers,.2)
        self.assertEqual(result["status"],"insufficient_evidence")
        self.assertNotIn("99 days",result["answer"])
        self.assertEqual(len(result["citation_checks"]),2)
        self.assertTrue(all(not c["supported"] for c in result["citation_checks"]))

    def test_api(self):
        with patch("rag.api.Settings",return_value=self.settings),TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code,200)
            r=client.post("/v1/ingest",files={"files":("policy.md",b"# Leave\nAnnual leave is 20 days.")},
                          data={"strategy":"recursive"})
            self.assertEqual(r.status_code,200,r.text)
            answer=client.post("/v1/ask",json={"question":"How much annual leave?"})
            self.assertEqual(answer.status_code,200,answer.text)
            self.assertIn("20 days",answer.json()["answer"])
            self.assertEqual(len(client.get("/v1/documents").json()["documents"]),1)
            self.assertEqual(client.post("/v1/reindex",json={"strategy":"fixed"}).status_code,200)
            self.assertEqual(client.post("/v1/ask",json={"question":"x"}).status_code,422)
            self.assertEqual(client.get("/openapi.json").status_code,200)
            self.assertEqual(client.get("/v1/documents/policy.md/sections").status_code,200)

    def test_api_token(self):
        with patch("rag.api.Settings",return_value=replace(self.settings,api_token="test-token")),TestClient(app) as client:
            self.assertEqual(client.get("/v1/documents").status_code,401)
            self.assertEqual(client.get("/v1/documents",headers={"Authorization":"Bearer test-token"}).status_code,200)

    def test_golden_dataset(self):
        cases=json.loads((ROOT/"evaluation"/"golden.json").read_text())
        self.assertGreaterEqual(len(cases),50)
        self.assertEqual(len({c["id"] for c in cases}),len(cases))
        self.assertTrue({"lookup","multi_hop","unanswerable","ambiguous"}<={c["type"] for c in cases})
        for case in cases:
            for expected in case["sources"]:
                source=ROOT/"sample_docs"/expected["document"]
                self.assertIn(expected["section"],[s.heading for s in load_document(source.name,source.read_bytes())])

if __name__=="__main__": unittest.main()
