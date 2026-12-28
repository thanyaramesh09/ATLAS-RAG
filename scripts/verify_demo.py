"""Deterministic simulation of a wrong generated claim; no API calls."""
from unittest.mock import patch
from dataclasses import replace
import json
from rag.config import Settings
from rag.models import Chunk, Hit
from rag.providers import Providers
from rag.generation import generate

def main():
    provider=Providers(replace(Settings(),embedding_provider="local",llm_provider="openai",api_key="sk-simulated"))
    evidence=Hit(Chunk("demo","hr.md","Annual leave",None,0,"recursive","Annual leave is 20 days.",[]),relevance=.9)
    def simulate(system,data):
        if "independent citation verifier" in system:
            return {"supported":False,"reason":"The evidence states 20 days, not 99 days."}
        return {"claims":[{"text":"Annual leave is 99 days.","citations":[1]}],"missing":""}
    with patch.object(provider,"json_chat",side_effect=simulate):
        result=generate("How much annual leave?",[evidence],provider,.2)
    print(json.dumps({"simulation":True,**result},indent=2))
if __name__=="__main__":main()
