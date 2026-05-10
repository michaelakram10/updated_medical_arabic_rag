from typing import List
from src.indexing.vector_store import VectorStoreManager
from src.utils.config import Config

class MedicalRetriever:
    def __init__(self, similarity_threshold=1.2):
        self.vs_manager = VectorStoreManager()
        self.vector_store = self.vs_manager.load_index()
        self.similarity_threshold = similarity_threshold

    def retrieve(self, query: str, k: int = 5) -> List[dict]:
        """
        Retrieves the top-k most relevant documents for a given Arabic query,
        filtered by a similarity threshold.
        """
        # Perform similarity search
        docs_and_scores = self.vector_store.similarity_search_with_score(query, k=k)
        
        results = []
        for doc, score in docs_and_scores:
            # FAISS score is L2 distance (lower is better). 
            # For simple thresholding, we check if the distance is below a certain limit.
            if score <= self.similarity_threshold:
                results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score
                })
            
        return results

    def retrieve_with_filter(self, query: str, category: str, k: int = 5) -> List[dict]:
        """
        Retrieves documents filtered by a specific medical category and similarity threshold.
        """
        docs_and_scores = self.vector_store.similarity_search_with_score(
            query, 
            k=k, 
            filter={"category": category}
        )
        
        results = []
        for doc, score in docs_and_scores:
            if score <= self.similarity_threshold:
                results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score
                })
            
        return results
