import pandas as pd
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.utils.config import Config

class ArabicPreprocessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", "!", "?", "،", " ", ""]
        )

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        
        # Normalize Alef and Yeh
        text = re.sub(r"[إأآ]", "ا", text)
        text = re.sub(r"ى", "ي", text)
        
        # Remove diacritics (Tashkeel)
        tashkeel_pattern = re.compile(r"[\u064B-\u0652]")
        text = re.sub(tashkeel_pattern, "", text)
        
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()
        
        return text

    def preprocess_dataframe(self, df):
        # We focus on the question and answer bodies
        df['q_body_clean'] = df['q_body'].apply(self.clean_text)
        df['a_body_clean'] = df['a_body'].apply(self.clean_text)
        
        # Create documents as combined pairs for the RAG context
        documents = []
        for _, row in df.iterrows():
            content = f"Question: {row['q_body_clean']}\nAnswer: {row['a_body_clean']}"
            metadata = {"category": row['category']}
            documents.append({"content": content, "metadata": metadata})
            
        return documents

    def chunk_documents(self, documents):
        chunked_docs = []
        for doc in documents:
            chunks = self.text_splitter.split_text(doc['content'])
            for chunk in chunks:
                chunked_docs.append({
                    "content": chunk,
                    "metadata": doc['metadata']
                })
        return chunked_docs
