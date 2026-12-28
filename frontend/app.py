"""Streamlit UI. All retrieval and generation go through FastAPI."""
import os
import re
import time
from urllib.parse import quote
import httpx
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

API=os.getenv("API_URL","http://127.0.0.1:8000")
TOKEN=os.getenv("API_TOKEN","")
st.set_page_config(page_title="AtlasRAG | Knowledge search",page_icon="🔎",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #f6f8fc;}
[data-testid="stHeader"] {background: #f6f8fc;}
[data-testid="stSidebar"] {background: #101a2c;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] label, [data-testid="stSidebar"] h2 {color:#edf2ff;}
.block-container {padding-top: 2.3rem; max-width: 1320px;}
[data-testid="stMetric"] {background:#ffffff;border:1px solid #dde5f0;border-radius:12px;padding:16px;}
[data-testid="stExpander"] {background:#fff;border-radius:10px;}
.stButton button,.stFormSubmitButton button {border-radius:9px;font-weight:600}
</style>
""",unsafe_allow_html=True)

def api(method,path,**kwargs):
    headers={"Authorization":f"Bearer {TOKEN}"} if TOKEN else {}
    try:
        with httpx.Client(timeout=180,headers=headers) as client:
            response=client.request(method,API+path,**kwargs)
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as exc:
        try: detail=exc.response.json().get("detail","Request failed")
        except Exception: detail="Request failed"
        st.error(f"API error ({exc.response.status_code}): {detail}")
    except httpx.RequestError:
        st.error("Cannot reach AtlasRAG API. Start the backend or check API_URL.")
    return None

def render_answer(result,prefix):
    confidence=result["confidence"]
    status=result["status"]
    if status=="insufficient_evidence":
        st.warning("Insufficient evidence")
    elif status=="partial":
        st.warning("Partially supported answer")
    else:
        st.success("Supported answer")
    # Use explicit anchors for citations, escaping document-provided Markdown.
    text=result["answer"]
    def escape_md(s):
        return re.sub(r"([\\`*_{}\[\]<>])",r"\\\1",s)
    claims=result["claims"]
    if claims:
        for claim in claims:
            links=" ".join(f"[[{n}]](#{prefix}-source-{n})" for n in claim["citations"])
            st.markdown(escape_md(claim["text"])+" "+links)
    else:
        st.write(text)
    if result["missing"]:
        st.caption("Missing context: "+result["missing"])
    cols=st.columns(4)
    for col,(label,key) in zip(cols,[("Confidence","composite"),("Retrieval","retrieval"),("Citation coverage","citation_coverage"),("Completeness","completeness")]):
        col.metric(label,f"{confidence[key]:.0%}")
    st.caption(result["confidence_note"]+" Verification: "+result["verification_mode"].replace("_"," "))
    st.subheader("Retrieved evidence")
    for source in result["sources"]:
        n=source["citation"]
        st.markdown(f'<div id="{prefix}-source-{n}"></div>',unsafe_allow_html=True)
        label=f"[{n}] {source['document']} · {source['section']}"
        with st.expander(label,expanded=n==1):
            st.caption(f"Chunk {source['chunk_index']} | strategy: {source['strategy']}"+(f" | page {source['page']}" if source["page"] else ""))
            st.progress(float(source["relevance"]),text=f"Relevance {source['relevance']:.0%}")
            st.code(source["text"],language=None,wrap_lines=True)
            st.caption(f"Dense {source['dense_score']:.3f} · BM25 {source['sparse_score']:.3f} · fusion {source['fusion_score']:.5f}")
    with st.expander("Citation verification",expanded=any(not c["supported"] for c in result["citation_checks"])):
        if result["citation_checks"]:
            for check in result["citation_checks"]:
                (st.success if check["supported"] else st.error)(f"Reference {check['citation']}: {check['reason']}")
                st.write(check["claim"])
        else: st.info("No claims were generated.")
    if status!="answered" and result["suggested_documents"]:
        st.caption("Documents to inspect manually: "+", ".join(dict.fromkeys(x["document"] for x in result["suggested_documents"])))

st.title("AtlasRAG")
st.caption("Internal knowledge search  /  Retrieval and citation verification")
health=api("GET","/health")
with st.sidebar:
    st.header("Knowledge workspace")
    if health:
        st.caption(f"{health['chunks']} indexed chunks · {health['strategy']}")
        st.caption(f"Embeddings: {health['embedding_provider']} | LLM: {health['llm_provider']} | Store: {health['vector_backend']}")
        if health["llm_provider"]=="local":
            st.info("Offline baseline — exact extraction, no hosted LLM.")
        if health["status"]!="ready":
            st.warning("Reindex after changing embedding provider.")
    st.divider()
    st.header("Retrieval settings")
    mode=st.radio("Search mode",["hybrid","dense","sparse"],format_func=lambda x:{"hybrid":"Hybrid · dense + BM25","dense":"Dense only","sparse":"BM25 only"}[x])
    weight=st.slider("Dense weight",0.0,1.0,0.7,0.05,disabled=mode!="hybrid")
    rerank=st.toggle("Rerank candidates",value=True)
    top_k=st.slider("Candidates per index",1,50,10)
    st.divider()
    st.caption("API endpoint")
    st.code(API,language=None)

ask_tab,docs_tab,eval_tab=st.tabs(["Ask & compare","Documents","Evaluation"])
with ask_tab:
    st.subheader("Ask your knowledge base")
    examples=["What does E_UPLOAD_413 mean and what is the gateway upload limit?",
              "What is the annual learning budget?","What is the CEO's personal mobile phone number?"]
    example=st.selectbox("Try a sample question",["Write my own"]+examples)
    with st.form("query"):
        question=st.text_area("Question",value="" if example=="Write my own" else example,placeholder="Ask about a policy, error code, or engineering process…",height=100)
        compare=st.checkbox("Compare hybrid and dense-only side by side",value=False)
        submit=st.form_submit_button("Search knowledge base",type="primary",use_container_width=True)
    if submit:
        if len(question.strip())<3:
            st.warning("Enter a question with at least three characters.")
        else:
            start=time.perf_counter()
            with st.spinner("Retrieving evidence and checking citations…"):
                payload={"question":question.strip(),"mode":mode,"dense_weight":weight,"rerank":rerank,"top_k":top_k}
                modes=["hybrid","dense"] if compare else [mode]
                st.session_state["results"]=[api("POST","/v1/ask",json={**payload,"mode":m}) for m in modes]
                st.session_state["elapsed"]=time.perf_counter()-start
    results=[r for r in st.session_state.get("results",[]) if r]
    if results:
        st.divider()
        st.caption(f"Query: {results[0]['question']} · {st.session_state.get('elapsed',0):.2f}s total")
        cols=st.columns(len(results))
        for col,result in zip(cols,results):
            with col:
                st.subheader({"hybrid":"Hybrid search","dense":"Dense search","sparse":"BM25 search"}[result["mode"]])
                render_answer(result,result["mode"])
with docs_tab:
    st.subheader("Document library")
    data=api("GET","/v1/documents")
    if data and data["documents"]:
        st.dataframe(data["documents"],use_container_width=True,hide_index=True)
        selected=st.selectbox("Inspect normalized document",["Select a document"]+[d["name"] for d in data["documents"]])
        if selected!="Select a document":
            content=api("GET",f"/v1/documents/{quote(selected,safe='')}/sections")
            if content:
                for section in content["sections"]:
                    with st.expander(section["heading"]):
                        st.code(section["text"],language=None,wrap_lines=True)
    else:
        st.info("No documents indexed. Upload files below or run the seed script.")
    st.subheader("Upload documents")
    strategy=st.selectbox("Chunking strategy",["recursive","fixed","semantic"])
    uploaded=st.file_uploader("Markdown, text, HTML or PDF",type=["md","markdown","txt","html","htm","pdf"],accept_multiple_files=True)
    a,b=st.columns(2)
    if a.button("Index uploaded files",type="primary",disabled=not uploaded,use_container_width=True):
        with st.spinner("Parsing, embedding and rebuilding indexes…"):
            result=api("POST","/v1/ingest",files=[("files",(f.name,f.getvalue(),f.type)) for f in uploaded],data={"strategy":strategy})
        if result:
            st.session_state.pop("results",None)
            st.success(f"Indexed {result['chunks']} chunks. Skipped {result['duplicates_skipped']} duplicates.")
    if b.button("Reindex existing documents",use_container_width=True):
        with st.spinner("Rebuilding document chunks…"):
            result=api("POST","/v1/reindex",json={"strategy":strategy})
        if result:
            st.session_state.pop("results",None)
            st.success(f"Reindexed {result['chunks']} chunks.")
    with st.expander("Deduplication report"):
        if st.button("Load duplicate report"):
            duplicates=api("GET","/v1/duplicates")
            if duplicates is not None:
                st.json(duplicates)
with eval_tab:
    st.subheader("Evaluation report")
    st.write("Use the same golden dataset to compare retrieval modes and chunking approaches.")
    import json
    from pathlib import Path
    baseline=Path(__file__).resolve().parents[1]/"evaluation"/"baseline"/"summary.json"
    live=Path(__file__).resolve().parents[1]/"evaluation"/"results"/"summary.json"
    prefer_live=st.checkbox("Show latest result instead of bundled baseline",value=False)
    path=live if prefer_live and live.exists() else baseline
    if path.exists():
        report=json.loads(path.read_text())
        st.caption(report["evaluation"])
        st.dataframe(report["results"],use_container_width=True,hide_index=True)
        import pandas as pd
        frame=pd.DataFrame(report["results"])
        frame["configuration"]=frame["strategy"]+" / "+frame["mode"]
        st.bar_chart(frame.set_index("configuration")[["correctness","retrieval_recall","retrieval_precision"]])
    else: st.info("Run the evaluation command to generate a report.")
    st.code("python -m evaluation.run\npython -m evaluation.run --hosted",language="bash")
    st.caption("Offline exact-match faithfulness is a proxy, not certified semantic correctness. Hosted evaluation may incur charges.")
