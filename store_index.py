"""One-time indexing: load PDFs, chunk, embed and upsert into Pinecone."""
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from src.helper import load_pdf_files, text_split, download_hugging_face_embeddings

load_dotenv()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = "medical-chatbot"
if index_name not in [i.name for i in pc.list_indexes()]:
    pc.create_index(
        name=index_name, dimension=384, metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
documents = load_pdf_files()
chunks = text_split(documents)
embeddings = download_hugging_face_embeddings()
PineconeVectorStore.from_documents(chunks, embeddings, index_name=index_name)
print(f"Indexed {len(chunks)} chunks into Pinecone index '{index_name}'.")
