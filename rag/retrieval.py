import math
from collections import Counter
import numpy as np
from .providers import tokenize, cosine
from .models import Hit

class SparseIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.tokens = [tokenize(c.section+" "+c.text) for c in chunks]
        self.avgdl = sum(map(len,self.tokens))/max(1,len(chunks))
        self.df = Counter(t for doc in self.tokens for t in set(doc))
        self.bm25 = None
        if chunks and self.avgdl:
            try:
                from rank_bm25 import BM25Okapi
                self.bm25 = BM25Okapi(self.tokens)
            except ImportError:
                pass

    def search(self, question, k):
        query = tokenize(question)
        if self.bm25 is not None:
            scores = self.bm25.get_scores(query)
        else:
            scores = []
            for doc in self.tokens:
                freq = Counter(doc)
                score = 0.
                for term in query:
                    tf = freq[term]
                    idf = math.log(1+(len(self.tokens)-self.df[term]+0.5)/(self.df[term]+0.5))
                    score += idf*tf*2.5/(tf+1.5*(0.25+0.75*len(doc)/max(self.avgdl,1)))
                scores.append(score)
        return sorted([(c.id,float(s)) for c,s in zip(self.chunks,scores) if s>0],key=lambda x:(-x[1],x[0]))[:k]

def rrf(dense, sparse, dense_weight=0.7, constant=60):
    ranks = {}
    for entries,weight in [(dense,dense_weight),(sparse,1-dense_weight)]:
        if not weight:
            continue
        for rank,(ident,_) in enumerate(entries,1):
            ranks[ident] = ranks.get(ident,0)+weight/(constant+rank)
    return sorted(ranks.items(),key=lambda x:(-x[1],x[0]))

class Retriever:
    def __init__(self, chunks, providers, dense_collection=None):
        self.chunks = chunks
        self.by_id = {c.id:c for c in chunks}
        self.sparse = SparseIndex(chunks)
        self.providers = providers
        self.collection = dense_collection

    def dense_search(self, vector, k):
        if not self.chunks:
            return []
        if self.collection is not None:
            result = self.collection.query(query_embeddings=[vector],n_results=min(k,len(self.chunks)),include=["distances"])
            return [(ident,1-float(distance)) for ident,distance in zip(result["ids"][0],result["distances"][0])]
        return sorted([(c.id,cosine(c.embedding,vector)) for c in self.chunks],key=lambda x:(-x[1],x[0]))[:k]

    def search(self, request, settings):
        if not self.chunks:
            return []
        vector = self.providers.embed([request.question])[0]
        k = request.top_k or settings.top_k
        dense = self.dense_search(vector,k)
        sparse = self.sparse.search(request.question,k)
        dm, sm = dict(dense),dict(sparse)
        weight = settings.dense_weight if request.dense_weight is None else request.dense_weight
        ranked = rrf(dense,sparse,weight) if request.mode=="hybrid" else (dense if request.mode=="dense" else sparse)
        hits = [Hit(self.by_id[i],dm.get(i,cosine(self.by_id[i].embedding,vector)),sm.get(i,0),score)
                for i,score in ranked[:20]]
        if request.rerank:
            for hit, score in zip(hits,self.providers.rerank(request.question,hits)):
                hit.relevance = score
            hits.sort(key=lambda h:(-h.relevance,-h.fusion_score,h.chunk.id))
        else:
            # Keep the retrieval ranking; compute mode-independent confidence signal.
            from .providers import overlap_score
            for hit in hits:
                hit.relevance = min(1.,0.8*overlap_score(request.question,hit.chunk.section+" "+hit.chunk.text)+0.2*max(0,hit.dense_score))
        return hits[:settings.rerank_top_k]
