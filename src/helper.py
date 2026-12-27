"""Helpers for loading PDFs, chunking text and creating embeddings."""
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


def load_pdf_files(data_dir="data/"):
    """Load all PDFs from the data directory."""
    loader = DirectoryLoader(data_dir, glob="*.pdf", loader_cls=PyPDFLoader)
    return loader.load()


def text_split(documents):
    """Split documents into small chunks so retrieval stays focused.

    Chunk size ~273 characters keeps short medical definitions intact,
    and a small overlap preserves context at chunk boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=273, chunk_overlap=20)
    return splitter.split_documents(documents)


def download_hugging_face_embeddings():
    """Open-source sentence-transformer embeddings (384-dim)."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
