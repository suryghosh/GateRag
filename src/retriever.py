import os
import faiss
import numpy as np
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer

# We use all-MiniLM-L6-v2 because it is lightning fast on CPU 
# and produces 384-dimensional vectors, keeping memory usage low.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
PAPER_DIR = "data/papers/"

class DocumentRetriever:
    def __init__(self, chunk_size=500, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # CHANGED: Renamed self.encoder to self.model to fix the burst embedding bug
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.index = None
        self.metadata = []  # Stores the actual text and citation data

    def extract_text_and_chunk(self):
        """Reads the 3 exact PDFs and chunks them with citation metadata."""
        papers = ["attention.pdf", "moshi.pdf", "dynamic_chunking.pdf"]
        all_chunks = []

        for paper in papers:
            path = os.path.join(PAPER_DIR, paper)
            if not os.path.exists(path):
                print(f"Warning: {paper} not found in {PAPER_DIR}")
                continue

            doc = fitz.open(path)
            full_text = ""
            for page in doc:
                full_text += page.get_text("text") + " "

            words = full_text.split()
            # Sliding window chunking
            for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
                chunk = " ".join(words[i:i + self.chunk_size])
                if not chunk.strip():
                    continue
                all_chunks.append({
                    "text": chunk,
                    "source": paper  # Required for strict citation later
                })
        return all_chunks

    def build_index(self):
        """Embeds the chunks and builds the FAISS index."""
        print("Extracting and chunking papers...")
        self.metadata = self.extract_text_and_chunk()
        
        if not self.metadata:
            raise ValueError("No text found. Did you put the PDFs in data/papers/?")

        print(f"Building index for {len(self.metadata)} chunks...")
        texts = [item["text"] for item in self.metadata]
        
        # CHANGED: Updated to use self.model
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        
        # FAISS IndexFlatL2 uses Euclidean distance. Lower score = better match.
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        print("FAISS index built successfully.")

    def search(self, query: str, top_k: int = 3):
        """Searches the index and returns text, source, and distance scores."""
        if not self.index:
            raise RuntimeError("Index not built. Call build_index() first.")

        # CHANGED: Updated to use self.model
        query_vector = self.model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_vector, k=top_k)

        results = []
        for i in range(top_k):
            idx = indices[0][i]
            dist = distances[0][i]
            
            if idx != -1:  # FAISS returns -1 if it can't find enough results
                match = self.metadata[idx]
                results.append({
                    "text": match["text"],
                    "source": match["source"],
                    "distance": float(dist) # We need this for the Decision Node
                })
        
        return results

# To test it standalone:
if __name__ == "__main__":
    retriever = DocumentRetriever(chunk_size=300, chunk_overlap=50)
    retriever.build_index()
    
    # Test a query that exists
    res = retriever.search("What is dynamic chunking in sequence modeling?")
    print(f"\nTop Match Distance: {res[0]['distance']}")
    print(f"Source: {res[0]['source']}")
    print(f"Preview: {res[0]['text'][:100]}...")