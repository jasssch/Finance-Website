import streamlit as st
import faiss
import json
import numpy as np
import pandas as pd
import os
import re
import fitz  # PyMuPDF for PDF handling
from sentence_transformers import SentenceTransformer

# ---- CONFIG ----
MODEL_NAME = "all-MiniLM-L6-v2"
DATA_DIR = "data"
PDF_DIR = "ebooks_pdf"
BOOKMARKS_PATH = os.path.join(DATA_DIR, "bookmarks.json")


# ---------- CORE DATA LOAD ----------
@st.cache_resource
def load_models_and_data():
    embedder = SentenceTransformer(MODEL_NAME)
    index = faiss.read_index(os.path.join(DATA_DIR, "ebooks.index"))
    with open(os.path.join(DATA_DIR, "metadata.json"), "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return embedder, index, metadata


embedder, index, metadata = load_models_and_data()
books = sorted({m["book"] for m in metadata})


# ---------- VECTOR SEARCH ----------
def search(query, k=10, book_filter=None):
    """Semantic search across all chunks."""
    q_emb = embedder.encode([query])
    D, I = index.search(q_emb, k * 3)  # oversample, then filter
    results = []
    for idx, dist in zip(I[0], D[0]):
        item = metadata[idx].copy()
        if book_filter and item["book"] not in book_filter:
            continue
        item["score"] = float(dist)
        results.append(item)
        if len(results) >= k:
            break
    return results


# ---------- EXAMPLES / CASES ----------
def get_example_chunks():
    ex_keywords = ["example", "case study", "illustration", "exercise", "worked out"]
    examples = []
    for item in metadata:
        text_lower = item["text"].lower()
        if any(k in text_lower for k in ex_keywords):
            examples.append(item)
    return examples


# ---------- ANALYTICS ----------
def get_book_stats():
    rows = []
    for b in books:
        chunks = [m for m in metadata if m["book"] == b]
        total_chars = sum(len(c["text"]) for c in chunks)
        rows.append(
            {
                "book": b,
                "chunks": len(chunks),
                "chars": total_chars,
            }
        )
    return pd.DataFrame(rows)


# ---------- PDF HELPERS ----------
@st.cache_resource
def load_pdf(book_name):
    """Open a PDF document by book filename."""
    pdf_path = os.path.join(PDF_DIR, book_name)
    if not os.path.exists(pdf_path):
        return None
    return fitz.open(pdf_path)


@st.cache_data
def get_page_previews(book_name, page_start, page_end, max_pages=3, zoom=1.5):
    """
    Render a few pages around the chunk as images, so you can visually study.
    """
    doc = load_pdf(book_name)
    if doc is None:
        return []

    start_idx = max(page_start - 1, 0)
    end_idx = min(page_end - 1, len(doc) - 1)

    pages_to_show = []
    for i in range(start_idx, min(end_idx + 1, start_idx + max_pages)):
        pages_to_show.append(i)

    images = []
    for i in pages_to_show:
        page = doc.load_page(i)
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        images.append(pix.tobytes("png"))  # raw PNG bytes
    return images


@st.cache_data
def get_pdf_bytes(book_name):
    """Return whole PDF file bytes for download/open."""
    pdf_path = os.path.join(PDF_DIR, book_name)
    if not os.path.exists(pdf_path):
        return None
    with open(pdf_path, "rb") as f:
        return f.read()


# ---------- BOOKMARKS HELPERS ----------
def load_bookmarks():
    if not os.path.exists(BOOKMARKS_PATH):
        return []
    try:
        with open(BOOKMARKS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_bookmarks(bookmarks):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(BOOKMARKS_PATH, "w", encoding="utf-8") as f:
        json.dump(bookmarks, f, ensure_ascii=False, indent=2)


def add_bookmark_from_chunk(chunk, note: str = ""):
    bookmarks = load_bookmarks()
    new_bm = {
        "book": chunk["book"],
        "page_start": chunk["page_start"],
        "page_end": chunk["page_end"],
        "headings": chunk.get("headings") or [],
        "note": note,
        "snippet": chunk["text"][:300],
    }
    bookmarks.append(new_bm)
    save_bookmarks(bookmarks)


def delete_bookmark(index: int):
    bookmarks = load_bookmarks()
    if 0 <= index < len(bookmarks):
        bookmarks.pop(index)
        save_bookmarks(bookmarks)


def find_chunk(book: str, page_start: int, page_end: int):
    """
    Find the original chunk in metadata based on book and page range.
    """
    for c in metadata:
        if (
            c["book"] == book
            and c["page_start"] == page_start
            and c["page_end"] == page_end
        ):
            return c
    return None


# ---------- TOPIC / HEADING PROCESSING ----------
def clean_heading(h: str) -> str:
    """Clean heading text and filter out garbage."""
    h = h.strip()
    if not h:
        return ""
    if len(h) < 4 or len(h) > 80:
        return ""
    if h.lower().startswith(("figure", "fig.", "table", "exhibit", "copyright")):
        return ""
    # remove page numbers or mostly digits
    if sum(ch.isalpha() for ch in h) == 0:
        return ""
    # collapse spaces
    h = re.sub(r"\s+", " ", h)
    return h


@st.cache_data
def build_topic_index():
    """
    Build:
      - topic_map: heading -> list of chunks
      - main_topics: sorted list of distinct headings (cleaned)
    """
    topic_map = {}
    for m in metadata:
        for raw in m.get("headings") or []:
            h = clean_heading(raw)
            if not h:
                continue
            topic_map.setdefault(h, []).append(m)
    topics = sorted(topic_map.keys())
    return topic_map, topics


topic_map, all_topics = build_topic_index()
example_chunks = get_example_chunks()


# ---------- STREAMLIT UI SETUP ----------
st.set_page_config(page_title="Finance Knowledge Dashboard", layout="wide")

# Session state defaults
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Global Search"
if "selected_chunk" not in st.session_state:
    st.session_state["selected_chunk"] = None
if "last_query" not in st.session_state:
    st.session_state["last_query"] = ""

PAGES = [
    "Global Search",
    "Topic Explorer",
    "Examples & Cases",
    "Book Analytics",
    "Bookmarks & Notes",
    "Detailed Study View",
]

st.sidebar.title("Finance Knowledge Hub")

# use session_state["active_page"] as default, but DO NOT use it as the widget key
current_default = st.session_state.get("active_page", "Global Search")
if current_default not in PAGES:
    current_default = "Global Search"

page = st.sidebar.radio(
    "Go to",
    PAGES,
    index=PAGES.index(current_default),
)

# keep session_state in sync with radio selection
st.session_state["active_page"] = page

st.sidebar.markdown("---")
selected_books = st.sidebar.multiselect(
    "Filter by book (optional)", options=books, default=[]
)
book_filter = selected_books if selected_books else None


# ------------------------------------------------------------------
# PAGE 1: GLOBAL SEARCH
# ------------------------------------------------------------------
if page == "Global Search":
    st.title("🔎 Global Search across all finance books")

    query = st.text_input(
        "Search like Google (concept, formula, regulation, etc.):",
        value=st.session_state.get("last_query", ""),
    )

    k = st.slider("Number of results", 5, 10, 7)

    if query:
        st.session_state["last_query"] = query
        with st.spinner("Searching across all books..."):
            results = search(query, k=k, book_filter=book_filter)

        if not results:
            st.info("No results found. Try different words or remove book filters.")
        else:
            for i, r in enumerate(results, start=1):
                st.markdown(
                    f"### {i}. {r['book']} (pages {r['page_start']}–{r['page_end']})"
                )
                st.caption(
                    f"Similarity score: {r['score']:.4f} (lower = more similar)"
                )

                # Short snippet
                snippet = r["text"][:600].replace("\n", " ")
                if len(r["text"]) > 600:
                    snippet += " ..."
                st.write(snippet)

                # Concepts / headings summary
                headings = [clean_heading(h) for h in (r.get("headings") or [])]
                headings = [h for h in headings if h]
                if headings:
                    st.markdown("**📌 Concepts / headings in this section:**")
                    for h in headings:
                        st.markdown(f"- {h}")
                else:
                    st.caption(
                        "No clear headings detected for this chunk (likely plain text)."
                    )

                # Bookmark + Detailed study controls
                col_a, col_b = st.columns(2)

                with col_a:
                    if st.button(
                        "📖 Study this section in detail",
                        key=f"detail_{i}_{r['book']}_{r['page_start']}",
                    ):
                        st.session_state["selected_chunk"] = r
                        st.session_state["active_page"] = "Detailed Study View"
                        st.rerun()

                with col_b:
                    note_key = f"note_{i}_{r['book']}_{r['page_start']}"
                    note = st.text_input(
                        "Optional note for bookmark:",
                        value="",
                        key=note_key,
                        label_visibility="collapsed",
                    )
                    if st.button(
                        "⭐ Add to bookmarks",
                        key=f"bm_{i}_{r['book']}_{r['page_start']}",
                    ):
                        add_bookmark_from_chunk(r, note)
                        st.success("Added to bookmarks!")

                st.divider()


# ------------------------------------------------------------------
# PAGE 2: TOPIC EXPLORER
# ------------------------------------------------------------------
elif page == "Topic Explorer":
    st.title("📚 Topic Explorer")

    st.markdown(
        "Browse **main topics and subtopics** extracted from chapter headings "
        "across all finance books."
    )

    # Filter topics by keyword
    filter_text = st.text_input(
        "Filter topics (e.g. 'CAPM', 'Value at Risk', 'AML'):",
        value="",
    ).strip()

    if filter_text:
        filtered_topics = [
            t for t in all_topics if filter_text.lower() in t.lower()
        ]
    else:
        filtered_topics = all_topics

    if not filtered_topics:
        st.info("No topics matched. Try a different filter.")
    else:
        topic = st.selectbox("Choose a main heading / topic:", options=filtered_topics)

        if topic:
            st.subheader(topic)

            # Chunks where this heading appears
            chunks_for_topic = topic_map.get(topic, [])

            # Collect sub-headings that co-occur with this topic
            sub_headings = set()
            for m in chunks_for_topic:
                for h in m.get("headings") or []:
                    clean = clean_heading(h)
                    if clean and clean != topic:
                        sub_headings.add(clean)

            sub_headings = sorted(sub_headings)
            if sub_headings:
                st.markdown("#### 📂 Related sub-topics")
                for sh in sub_headings[:20]:
                    st.markdown(f"- {sh}")

            st.markdown("#### 📄 Sections for this topic")

            for m in chunks_for_topic:
                if book_filter and m["book"] not in book_filter:
                    continue

                st.markdown(
                    f"**{m['book']}** (pages {m['page_start']}–{m['page_end']})"
                )
                snippet = m["text"][:700].replace("\n", " ")
                if len(m["text"]) > 700:
                    snippet += " ..."
                st.write(snippet)

                col_a, col_b = st.columns(2)
                with col_a:
                    if st.button(
                        "📖 Study this section in detail",
                        key=f"detail_topic_{m['book']}_{m['page_start']}",
                    ):
                        st.session_state["selected_chunk"] = m
                        st.session_state["active_page"] = "Detailed Study View"
                        st.rerun()
                with col_b:
                    note_key = f"note_topic_{m['book']}_{m['page_start']}"
                    note = st.text_input(
                        "Optional note for bookmark:",
                        value="",
                        key=note_key,
                        label_visibility="collapsed",
                    )
                    if st.button(
                        "⭐ Add to bookmarks",
                        key=f"bm_topic_{m['book']}_{m['page_start']}",
                    ):
                        add_bookmark_from_chunk(m, note)
                        st.success("Added to bookmarks!")

                st.divider()


# ------------------------------------------------------------------
# PAGE 3: EXAMPLES & CASES (filtered by topic/query)
# ------------------------------------------------------------------
elif page == "Examples & Cases":
    st.title("🧪 Examples & Case Studies")

    default_q = st.session_state.get("last_query", "")
    query = st.text_input(
        "Topic / keyword (we'll show examples related to this):",
        value=default_q,
    ).strip()

    max_items = st.slider("Max number of examples", 5, 20, 10)

    if not query:
        st.info("Enter a topic or keyword first (e.g. 'NPV', 'credit risk', 'AML').")
    else:
        q_lower = query.lower()
        st.session_state["last_query"] = query

        # Filter example chunks by keyword match
        filtered = []
        for r in example_chunks:
            if book_filter and r["book"] not in book_filter:
                continue
            if q_lower in r["text"].lower():
                filtered.append(r)
            if len(filtered) >= max_items:
                break

        if not filtered:
            st.info("No examples/cases found for this topic. Try nearby terms.")
        else:
            for i, r in enumerate(filtered, start=1):
                st.markdown(
                    f"### {i}. {r['book']} (pages {r['page_start']}–{r['page_end']})"
                )
                snippet = r["text"][:900].replace("\n", " ")
                if len(r["text"]) > 900:
                    snippet += " ..."
                st.write(snippet)

                col_a, col_b = st.columns(2)
                with col_a:
                    if st.button(
                        "📖 Study this section in detail",
                        key=f"detail_example_{r['book']}_{r['page_start']}",
                    ):
                        st.session_state["selected_chunk"] = r
                        st.session_state["active_page"] = "Detailed Study View"
                        st.rerun()
                with col_b:
                    note_key = f"note_example_{r['book']}_{r['page_start']}"
                    note = st.text_input(
                        "Optional note for bookmark:",
                        value="",
                        key=note_key,
                        label_visibility="collapsed",
                    )
                    if st.button(
                        "⭐ Add to bookmarks",
                        key=f"bm_example_{r['book']}_{r['page_start']}",
                    ):
                        add_bookmark_from_chunk(r, note)
                        st.success("Added to bookmarks!")

                st.divider()


# ------------------------------------------------------------------
# PAGE 4: BOOK ANALYTICS
# ------------------------------------------------------------------
elif page == "Book Analytics":
    st.title("📊 Book Analytics")

    df = get_book_stats()
    if book_filter:
        df = df[df["book"].isin(book_filter)]

    st.subheader("Overview")
    st.dataframe(df)

    st.subheader("Chunks per book")
    st.bar_chart(df.set_index("book")["chunks"])

    st.subheader("Approximate content size (characters)")
    st.bar_chart(df.set_index("book")["chars"])


# ------------------------------------------------------------------
# PAGE 5: BOOKMARKS & NOTES
# ------------------------------------------------------------------
elif page == "Bookmarks & Notes":
    st.title("⭐ Bookmarks & Notes")

    bookmarks = load_bookmarks()
    if book_filter:
        bookmarks = [b for b in bookmarks if b["book"] in book_filter]

    if not bookmarks:
        st.info(
            "No bookmarks yet. Add some from Global Search, Topic Explorer, or Examples."
        )
    else:
        for idx, bm in enumerate(bookmarks):
            st.markdown(
                f"### {idx + 1}. {bm['book']} (pages {bm['page_start']}–{bm['page_end']})"
            )
            if bm.get("headings"):
                st.markdown("**Concepts / headings:**")
                for h in bm["headings"]:
                    clean = clean_heading(h)
                    if clean:
                        st.markdown(f"- {clean}")
            if bm.get("note"):
                st.markdown(f"**Your note:** {bm['note']}")
            st.markdown(f"**Snippet:** {bm['snippet'].replace(chr(10), ' ')}")

            col_a, col_b = st.columns(2)
            with col_a:
                if st.button(
                    "📖 Study this section",
                    key=f"study_bm_{idx}",
                ):
                    chunk = find_chunk(
                        bm["book"], bm["page_start"], bm["page_end"]
                    )
                    if chunk:
                        st.session_state["selected_chunk"] = chunk
                        st.session_state["active_page"] = "Detailed Study View"
                        st.rerun()
                    else:
                        st.warning(
                            "Could not find the original section in metadata (index may need rebuilding)."
                        )
            with col_b:
                if st.button("🗑️ Delete bookmark", key=f"del_bm_{idx}"):
                    delete_bookmark(idx)
                    st.success("Bookmark deleted.")
                    st.rerun()

            st.divider()


# ------------------------------------------------------------------
# PAGE 6: DETAILED STUDY VIEW  (archive-style)
# ------------------------------------------------------------------
elif page == "Detailed Study View":
    st.title("🧠 Detailed Study View & Archive Search")

    chunk = st.session_state.get("selected_chunk")

    if not chunk:
        st.info(
            "Select a section first from Global Search, Topic Explorer, Examples, "
            "or Bookmarks by clicking 'Study this section in detail' or 'Study this section'."
        )
    else:
        st.markdown(
            f"### {chunk['book']} (pages {chunk['page_start']}–{chunk['page_end']})"
        )

        # Show headings clearly
        headings = [clean_heading(h) for h in (chunk.get("headings") or [])]
        headings = [h for h in headings if h]
        if headings:
            st.markdown("#### 📌 Concepts / headings in this section")
            for h in headings:
                st.markdown(f"- {h}")

        # Layout: text on the left, PDF preview & bookmark on the right
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("#### 📄 Full text of this section")
            st.write(chunk["text"])

            # Search WITHIN this section
            st.markdown("#### 🔍 Search inside this section")
            section_query = st.text_input(
                "Find words or phrases within this section:",
                value="",
                key="section_search",
            ).strip()
            if section_query:
                lines = [
                    ln.strip()
                    for ln in chunk["text"].split("\n")
                    if section_query.lower() in ln.lower()
                ]
                if lines:
                    for ln in lines[:30]:
                        st.markdown(f"- {ln}")
                    if len(lines) > 30:
                        st.caption(
                            f"... and {len(lines) - 30} more matches inside this section."
                        )
                else:
                    st.caption("No matches inside this section.")

        with col2:
            st.markdown("#### 📖 Book context")
            pdf_bytes = get_pdf_bytes(chunk["book"])
            if pdf_bytes:
                st.download_button(
                    label="⬇️ Download / open full PDF",
                    data=pdf_bytes,
                    file_name=chunk["book"],
                    mime="application/pdf",
                    key="download_full_pdf_detail",
                )
                st.caption(
                    f"Open the PDF and jump to pages {chunk['page_start']}–{chunk['page_end']}."
                )
            else:
                st.warning("PDF file not found on disk for this book.")

            previews = get_page_previews(
                chunk["book"],
                chunk["page_start"],
                chunk["page_end"],
                max_pages=3,
                zoom=1.3,
            )
            if previews:
                st.caption("Preview of nearby pages:")
                for img_bytes in previews:
                    st.image(img_bytes)
            else:
                st.caption("No page previews available.")

            st.markdown("---")
            st.markdown("#### ⭐ Bookmark this section")

            note = st.text_area(
                "Add an optional note to remember why this is important:",
                value="",
                key="detail_bm_note",
            )
            if st.button("Save bookmark from this view"):
                add_bookmark_from_chunk(chunk, note)
                st.success("Bookmark saved!")

        # Archive-style search across all books from here
        st.markdown("---")
        st.markdown("### 🗂 Archive search for related sections")

        archive_default = (
            headings[0]
            if headings
            else st.session_state.get("last_query", "")
        )
        archive_query = st.text_input(
            "Search across all books for related material:",
            value=archive_default,
            key="archive_query",
        ).strip()

        if archive_query:
            with st.spinner("Searching archive..."):
                archive_results = search(
                    archive_query, k=10, book_filter=book_filter
                )

            for i, r in enumerate(archive_results, start=1):
                st.markdown(
                    f"**{i}. {r['book']} (pages {r['page_start']}–{r['page_end']})**"
                )
                snippet = r["text"][:300].replace("\n", " ")
                if len(r["text"]) > 300:
                    snippet += " ..."
                st.write(snippet)
                if st.button(
                    "Study this related section",
                    key=f"archive_detail_{i}_{r['book']}_{r['page_start']}",
                ):
                    st.session_state["selected_chunk"] = r
                    st.session_state["active_page"] = "Detailed Study View"
                    st.rerun()
