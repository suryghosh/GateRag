import time
import asyncio
import numpy as np
from src.retriever import DocumentRetriever
from src.models import StandInGroqClient, RealGroqClient

CONFIDENCE_THRESHOLD = 1.15 
EMBEDDING_VERIFY_THRESHOLD = 1.0 

class AdaptivePipeline:
    # UPDATED: Accept settings in initialization
    def __init__(self, use_real_api=False, chunk_size=300, chunk_overlap=50, top_k=3):
        self.top_k = top_k
        self.retriever = DocumentRetriever(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.retriever.build_index()
        self.llm = RealGroqClient() if use_real_api else StandInGroqClient()
        self.cache = {}

    async def process_query(self, query: str, is_burst_traffic: bool = False):
        start_time = time.time()
        
        if query in self.cache:
            return {
                "answer": self.cache[query],
                "status": "success_cache_hit",
                "total_ms": (time.time() - start_time) * 1000,
                "tokens_in": 0, "tokens_out": 0
            }

        tokens_in = 0
        tokens_out = 0
        
        try:
            # UPDATED: Use dynamic top_k
            retrieved_chunks = self.retriever.search(query, top_k=self.top_k)
            
            # (The rest of your process_query code remains exactly the same below this line)
            if retrieved_chunks[0]['distance'] > CONFIDENCE_THRESHOLD:
                return {
                    "answer": "I cannot answer this based on the provided papers.",
                    "status": "refused_by_threshold",
                    "total_ms": (time.time() - start_time) * 1000,
                    "tokens_in": tokens_in, "tokens_out": tokens_out
                }

            context = "\n".join([f"Source [{c['source']}]: {c['text']}" for c in retrieved_chunks])

            draft_sys = "Answer strictly using context. Cite source in brackets like [moshi.pdf]."
            draft_prompt = f"Context:\n{context}\n\nQuery: {query}"
            
            drafted_answer = ""
            try:
                async for chunk in self.llm.generate_stream(draft_prompt, draft_sys):
                    drafted_answer += chunk
                    tokens_out += 1 
            except asyncio.CancelledError:
                return {"status": "aborted_by_client", "total_ms": 0, "tokens_in": 0, "tokens_out": tokens_out}
            
            tokens_in += int(len(draft_prompt.split()) * 1.3)

            if is_burst_traffic:
                draft_vec = self.retriever.model.encode([drafted_answer])
                context_vec = self.retriever.model.encode([context])
                distance = np.linalg.norm(draft_vec - context_vec)
                
                if distance > EMBEDDING_VERIFY_THRESHOLD:
                    status = "refused_by_local_embedding_verification"
                    final_answer = "I cannot guarantee the accuracy of this answer."
                else:
                    status = "success_burst_embedding_verified"
                    final_answer = drafted_answer
            else:
                status = "success_verified" 
                final_answer = drafted_answer

            if "success" in status:
                self.cache[query] = final_answer

            return {
                "answer": final_answer,
                "status": status,
                "total_ms": (time.time() - start_time) * 1000,
                "tokens_in": tokens_in, "tokens_out": tokens_out
            }

        except Exception as e:
            return {
                "answer": "System overloaded.",
                "status": f"failed_error_{str(e)}",
                "total_ms": (time.time() - start_time) * 1000,
                "tokens_in": tokens_in, "tokens_out": tokens_out
            }