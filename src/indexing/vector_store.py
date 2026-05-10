import os
import torch
from tqdm import tqdm
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
from src.utils.config import Config

class SimpleEmbeddings(Embeddings):
    """
    A stable wrapper around sentence-transformers that properly implements
    the LangChain Embeddings interface without causing Windows access violations.
    """
    def __init__(self, model_name):
        # Auto-detect GPU if available, otherwise CPU
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts):
        """Embed a list of documents."""
        return self.model.encode(texts, normalize_embeddings=True).tolist()
    
    def embed_query(self, text):
        """Embed a single query."""
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()

class VectorStoreManager:
    def __init__(self):
        self.model_name = Config.EMBEDDING_MODEL
        self.index_path = Config.VECTOR_STORE_PATH
        
        # Initialize the embedding model using our simple internal wrapper
        self.embeddings = SimpleEmbeddings(self.model_name)
        
        if Config.HF_TOKEN:
            os.environ["HUGGINGFACEHUB_API_TOKEN"] = Config.HF_TOKEN

    def create_index(self, chunks, batch_size=1000):
        """
        Creates a FAISS index incrementally to avoid memory crashes and hanging.
        """
        texts = [chunk['content'] for chunk in chunks]
        metadatas = [chunk['metadata'] for chunk in chunks]
        
        print(f"Indexing {len(texts)} chunks using {self.model_name} (Batch Size: {batch_size})...")
        
        # 1. Initialize index with the first batch
        initial_texts = texts[:batch_size]
        initial_metadatas = metadatas[:batch_size]
        vector_store = FAISS.from_texts(initial_texts, self.embeddings, metadatas=initial_metadatas)
        
        # 2. Add remaining chunks in batches
        for i in tqdm(range(batch_size, len(texts), batch_size), desc="Indexing Progress"):
            batch_texts = texts[i : i + batch_size]
            batch_metadatas = metadatas[i : i + batch_size]
            vector_store.add_texts(batch_texts, metadatas=batch_metadatas)
        
        return vector_store

    def save_index(self, vector_store):
        """Saves the FAISS index to the local disk."""
        if not os.path.exists(self.index_path):
            os.makedirs(self.index_path)
        
        vector_store.save_local(self.index_path)
        print(f"Vector store saved to {self.index_path}")

    def load_index(self):
        """Loads the FAISS index from the local disk."""
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"No vector store found at {self.index_path}. Please index the data first.")
        
        vector_store = FAISS.load_local(
            self.index_path, 
            self.embeddings, 
            allow_dangerous_deserialization=True
        )
        print(f"Vector store loaded from {self.index_path}")
        return vector_store
