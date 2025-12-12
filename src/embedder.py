import os
import hashlib
import subprocess
from pathlib import Path
from typing import List, Dict

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

# ------------------------------
# CONFIGURATION
# ------------------------------
GITHUB_REPO_URL = "https://github.com/Epwo/Ewann-s-brain.git"
LOCAL_REPO_PATH = "./2ndBrain"
VECTOR_DB_PATH = "./vector_db"
EMBEDDING_MODEL = "text-embedding-3-small"  # or any model you prefer
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


# ------------------------------
# 1. Clone or pull the repo
# ------------------------------
def clone_or_pull_repo():
    if not Path(LOCAL_REPO_PATH).exists():
        print("Cloning repo...")
        subprocess.run(["git", "clone", GITHUB_REPO_URL, LOCAL_REPO_PATH], check=True)
    else:
        print("Updating repo...")
        subprocess.run(["git", "-C", LOCAL_REPO_PATH, "pull"], check=True)


# ------------------------------
# 2. Hash a file for incremental updates
# ------------------------------
def compute_file_hash(path: str) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        sha.update(f.read())
    return sha.hexdigest()


# ------------------------------
# 3. Load all text files from repo
# ------------------------------
def load_repo_files() -> List[Path]:
    exts = [".md", ".txt", ".rst", ".py"]  # any file types you want
    return [p for p in Path(LOCAL_REPO_PATH).rglob("*") if p.suffix in exts]


# ------------------------------
# 4. Build chunks
# ------------------------------
def chunk_text(text: str) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_text(text)


# ------------------------------
# 5. Embed & store in Chroma (incremental) with metadata
# ------------------------------
def sync_embeddings(db: Chroma):
    print("\nLoading vector DB...")

    # Load existing metadata
    existing_docs = db.get()
    existing_hashes = {m.get("file_hash") for m in existing_docs.get("metadatas", [])}

    changed_chunks = []

    for file in load_repo_files():
        file_hash = compute_file_hash(file)
        file_path = str(file)

        if file_hash in existing_hashes:
            continue  # skip unchanged

        with open(file, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        # Extract first line for metadata
        first_line = content.strip().split("\n")[0] if content else ""

        # Prepend filename + first line to content for embedding
        enriched_text = f"[FILE: {file_path}] [TITLE: {first_line}] {content}"

        chunks = chunk_text(enriched_text)

        for i, chunk in enumerate(chunks):
            changed_chunks.append(
                {
                    "id": f"{file_path}::chunk_{i}",
                    "text": chunk,
                    "metadata": {
                        "id": f"{file_path}::chunk_{i}",
                        "source": file_path,
                        "file_hash": file_hash,
                        "chunk_id": f"{file_path}::chunk_{i}",
                        "title": os.path.basename(file_path),  # new metadata field
                    },
                }
            )

    def batch(iterable, batch_size=5000):
        for i in range(0, len(iterable), batch_size):
            yield iterable[i : i + batch_size]

    if changed_chunks:
        print(f"Adding {len(changed_chunks)} new chunks...")
        for chunk_batch in tqdm(batch(changed_chunks, batch_size=5000)):
            db.add_texts(
                ids=[c["id"] for c in chunk_batch],
                texts=[c["text"] for c in chunk_batch],
                metadatas=[c["metadata"] for c in chunk_batch],
            )
        print("DB updated.")
        return True
    else:
        print("Nothing changed.")
        return False


# ------------------------------
# 6. Query function for a local LLM
# ------------------------------
def query_local_rag(db: Chroma, query: str, llm_call_fn):
    """
    llm_call_fn: a function that takes (prompt: str) -> str
    and calls your local LLM API (Ollama, LM Studio, etc.)
    """

    docs = db.similarity_search(query, k=4)

    context = "\n\n".join(
        [f"[Title : {d.metadata.get('filename')}] {d.page_content}" for d in docs]
    )

    prompt = f"""
Tu es un assistant de RAG.
Tu es connecté a une base de données, qui sont les notes de l'utilisateur.
Quand tu peux réponds en citant les sources.
L'utilisateur a pose la question : {query}
Et le moteur de RAG a renvoyé :
------
{context}
-----
Porte une attention particulière au Titre pour trier les documents pertinents ou non.
Réponds en francais,
"""

    return llm_call_fn(prompt)


import requests


def local_qwen(prompt: str) -> str:
    API_URL = "http://localhost:8000/v1/chat/completions"
    MODEL = "Qwen/Qwen3-4B-Instruct-2507-FP8"  # or whatever model you're using
    print(f"Question : {prompt}")
    response = requests.post(
        API_URL,
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 512,
        },
    )
    data = response.json()

    print(f'Answer:{data.get("choices")[0].get("message").get("content")}')
    return data  # adjust depending on your vLLM server response format


# ------------------------------
# MAIN
# ------------------------------
if __name__ == "__main__":

    embeddings = HuggingFaceEmbeddings(
        model_name="Qwen/Qwen3-Embedding-0.6B", model_kwargs={"device": "cuda:1"}
    )
    db = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)

    # clone_or_pull_repo()
    # sync_embeddings(db)
    print("\nReady to be queried.")
    # input()
    query = "peut tu m'en dire plus sur le personnage du voyageur fou"
    answer = query_local_rag(db, query, local_qwen)
