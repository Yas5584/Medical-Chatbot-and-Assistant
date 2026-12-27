# RAG Medical Chatbot

A retrieval-augmented medical chatbot that answers questions only from
retrieved medical document context, reducing hallucination.

## Architecture
1. Medical PDFs are loaded with LangChain document loaders.
2. Text is split with `RecursiveCharacterTextSplitter`
   (chunk size ~273 characters, overlap 20) so short medical
   definitions stay intact and retrieval stays focused.
3. Chunks are embedded with open-source HuggingFace embeddings
   (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim).
4. Embeddings are stored in a Pinecone vector index.
5. At query time, the question is embedded, the top-3 similar chunks
   are retrieved from Pinecone, and LangChain passes them with a
   grounded prompt to the LLM. If the context is insufficient, the
   bot says it does not know instead of hallucinating.

## Tech stack
- LangChain (RAG pipeline)
- Pinecone (vector database)
- HuggingFace sentence-transformers (embeddings)
- Flask (web UI)

## Run locally
```bash
pip install -r requirements.txt
# .env: PINECONE_API_KEY=..., OPENAI_API_KEY=...
python store_index.py   # index PDFs from data/
python app.py           # http://localhost:8080
```

## Evaluation
Tested manually with sample medical questions; answers were checked
for faithfulness/groundedness against the retrieved chunks.
