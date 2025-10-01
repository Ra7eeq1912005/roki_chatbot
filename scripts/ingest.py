import os, re, json
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

DATA_PATH = "data/original_dataset.csv"
INDEX_DIR = "index"
DOCS_JSON = os.path.join(INDEX_DIR, "docs.json")
FAISS_INDEX = os.path.join(INDEX_DIR, "faiss.index")
EMB_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def normalize_text(text: str) -> str:
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()

def build_documents(df: pd.DataFrame):
    docs = []
    for i, row in df.iterrows():
        fields = []
        for col in df.columns:
            val = normalize_text(row[col])
            if val:
                fields.append(f"{col}: {val}")
        content = "\n".join(fields)
        docs.append({
            "id": f"row-{i}",
            "content": content,
            "metadata": {"row_index": int(i)}
        })
    return docs

def main():
    os.makedirs(INDEX_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    docs = build_documents(df)

    model = SentenceTransformer(EMB_MODEL_NAME)
    embeddings = model.encode([d["content"] for d in docs], batch_size=64, convert_to_numpy=True, show_progress_bar=True)
    embeddings = embeddings.astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    faiss.write_index(index, FAISS_INDEX)
    with open(DOCS_JSON, "w") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)

    print(f"Indexed {len(docs)} documents into {FAISS_INDEX}")

if __name__ == "__main__":
    main()
