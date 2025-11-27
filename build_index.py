# build_index.py
import fitz  # PyMuPDF
import os
import json
from sentence_transformers import SentenceTransformer
import faiss
import re

DATA_DIR = "ebooks_pdf"
OUTPUT_DIR = "data"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_CHAR = 4000       # size of text chunk
OVERLAP_CHAR = 800      # overlap between chunks

os.makedirs(OUTPUT_DIR, exist_ok=True)
embedder = SentenceTransformer(MODEL_NAME)

def extract_text_from_pdf(path):
    doc = fitz.open(path)
    pages = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        txt = page.get_text("text")
        pages.append({"page_num": page_num + 1, "text": txt})
    return pages

def detect_headings(page_text):
    """
    Simple heuristic: lines in ALL CAPS or numbered headings.
    """
    headings = []
    for line in page_text.splitlines():
        line_clean = line.strip()
        if not line_clean:
            continue
        # e.g., "1. INTRODUCTION"
        if re.match(r"^\d+[\.\)]\s", line_clean):
            headings.append(line_clean)
        # ALL CAPS short lines
        elif line_clean.isupper() and len(line_clean.split()) <= 8:
            headings.append(line_clean)
    return headings

def chunk_book(pages, book_name):
    chunks = []
    if not pages:
        return chunks

    current = ""
    start_page = pages[0]["page_num"]
    last_page = start_page
    current_headings = set()

    for p in pages:
        page_text = (p["text"] or "").strip()
        if not page_text:
            continue

        page_headings = detect_headings(page_text)
        current_headings.update(page_headings)

        # If we can add this page to the current chunk, do it
        if len(current) + len(page_text) <= CHUNK_CHAR or current == "":
            current = (current + "\n\n" + page_text).strip()
            last_page = p["page_num"]
        else:
            # save current chunk
            chunks.append({
                "book": book_name,
                "page_start": start_page,
                "page_end": last_page,
                "text": current,
                "headings": list(current_headings),
            })

            # start new chunk with overlap
            overlap = current[-OVERLAP_CHAR:]
            current = (overlap + "\n\n" + page_text).strip()
            start_page = max(p["page_num"] - 1, 1)
            last_page = p["page_num"]
            current_headings = set(page_headings)

    # last chunk
    if current.strip():
        chunks.append({
            "book": book_name,
            "page_start": start_page,
            "page_end": last_page,
            "text": current.strip(),
            "headings": list(current_headings),
        })

    return chunks

def build_index():
    all_chunks = []

    for fname in os.listdir(DATA_DIR):
        if not fname.lower().endswith(".pdf"):
            continue
        path = os.path.join(DATA_DIR, fname)
        print(f"Processing {fname}...")
        pages = extract_text_from_pdf(path)
        book_chunks = chunk_book(pages, fname)
        all_chunks.extend(book_chunks)
        print(f"  -> {len(book_chunks)} chunks")

    texts = [c["text"] for c in all_chunks]
    print(f"Total chunks: {len(texts)}")
    print("Computing embeddings...")

    embeddings = embedder.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(OUTPUT_DIR, "ebooks.index"))
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print("Done. Files saved in data/")

if __name__ == "__main__":
    build_index()
