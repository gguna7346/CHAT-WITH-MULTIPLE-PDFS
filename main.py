import os
import re
import csv
import io
import json
import uuid
import shutil
import warnings
from datetime import datetime
from html import escape

# Suppress harmless library deprecation warnings from cluttering terminal
warnings.filterwarnings("ignore")

# Prevent Streamlit watcher from triggering torchvision lazy-import errors on transformers modules
try:
    import streamlit.watcher.local_sources_watcher as _lsw
    _orig_get_module_paths = _lsw.get_module_paths

    def _safe_get_module_paths(module):
        name = getattr(module, "__name__", "") or ""
        if name.startswith("transformers.") or name == "transformers":
            return set()
        return _orig_get_module_paths(module)

    _lsw.get_module_paths = _safe_get_module_paths
except Exception:
    pass

CHAT_DIR = "chats"
os.makedirs(CHAT_DIR, exist_ok=True)
GLOBAL_CSV_PATH = "chat_history.csv"

import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain
from htmlTemplates import css, bot_template, user_template
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate


@st.cache_resource
def get_embedding_model():
    """Load and cache the HuggingFace embedding model for fast reuse."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def clean_extracted_text(text):
    """Normalize extracted PDF text and reconnect hyphenated line breaks."""
    if not text:
        return ""
    # Reconnect words split across lines by hyphens (e.g. 'informa-\ntion' -> 'information')
    text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
    text = text.replace('\r', '')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def get_chunk_snippet(chunk_text, max_len=140):
    """Extract a representative, clean sentence or snippet from a chunk for citation."""
    cleaned = " ".join((chunk_text or "").split())
    if not cleaned:
        return "Relevant excerpt"
    if len(cleaned) <= max_len:
        return cleaned

    truncated = cleaned[:max_len]
    last_punct = max(truncated.rfind('.'), truncated.rfind(';'), truncated.rfind(','))
    if last_punct > 50:
        return truncated[:last_punct + 1] + "..."
    return truncated + "..."


def get_page_description(page_text):
    """Generate a brief description of page content (used for backwards compatibility)."""
    return get_chunk_snippet(page_text, max_len=140)


def split_page_paragraphs(page_text):
    """Split page text into coherent paragraphs for backwards compatibility."""
    page_text = clean_extracted_text(page_text)
    if not page_text:
        return []
    parts = [p.strip() for p in page_text.split('\n\n') if p.strip()]
    if parts:
        return parts
    return [page_text]


def build_citation_sources(docs):
    """Build unique, detailed citation entries from retrieved document chunks."""
    citations = []
    seen = set()

    for doc in docs:
        metadata = getattr(doc, "metadata", {}) or {}
        source = metadata.get("source", "Unknown source")
        page_number = metadata.get("page_number")
        page_content = getattr(doc, "page_content", "") or ""

        # Prefer specific chunk snippet, then page_description, then fresh snippet
        description = (
            metadata.get("snippet")
            or metadata.get("page_description")
            or get_chunk_snippet(page_content)
        )

        key = (source, page_number, description[:50])
        if key in seen:
            continue

        seen.add(key)
        citations.append({
            "source": source,
            "page_number": page_number,
            "description": description,
        })

    return citations


def format_answer_with_citations(answer, docs):
    """Append formatted source citations to the model answer."""
    cleaned_answer = (answer or "").strip()
    citations = build_citation_sources(docs)

    if not citations:
        return cleaned_answer

    citation_lines = []
    for index, citation in enumerate(citations, start=1):
        if citation.get("page_number") is not None:
            page_label = f"Page {citation['page_number']}"
        else:
            page_label = "Page information unavailable"

        desc = (citation.get("description") or "").strip()
        if desc:
            citation_lines.append(
                f"[{index}] {citation['source']}, {page_label} — {desc}"
            )
        else:
            citation_lines.append(
                f"[{index}] {citation['source']}, {page_label}"
            )

    return cleaned_answer + "\n\nSources:\n" + "\n".join(citation_lines)


def render_bot_message_content(text):
    """Render markdown bot responses with an expandable, styled source citation block."""
    if not text:
        return ""

    if "\n\nSources:\n" not in text and "\nSources:\n" not in text:
        return escape(text).replace("\n", "<br>")

    parts = text.split("\n\nSources:\n", 1) if "\n\nSources:\n" in text else text.split("\nSources:\n", 1)
    answer_text, citation_text = parts[0], parts[1]
    answer_html = escape(answer_text).replace("\n", "<br>")

    citation_lines = [line.strip() for line in citation_text.splitlines() if line.strip()]
    citation_items = []
    for line in citation_lines:
        citation_items.append(
            f"<div class='citation-item'>{escape(line)}</div>"
        )

    citation_block = (
        "<details class='citation-details' open>"
        f"<summary><strong>Verified Sources & Citations</strong> <span class='citation-count'>({len(citation_lines)})</span></summary>"
        f"<div class='citation-list'>{''.join(citation_items)}</div>"
        "</details>"
    )

    return f"{answer_html}<div class='citation-block'>{citation_block}</div>"


def save_uploaded_pdfs_to_disk(chat_id, pdf_docs):
    """Permanently store uploaded PDF files in chats/<chat_id>_docs/ on disk."""
    doc_dir = os.path.join(CHAT_DIR, f"{chat_id}_docs")
    os.makedirs(doc_dir, exist_ok=True)

    saved_info = []
    for pdf in pdf_docs:
        filename = getattr(pdf, 'name', 'Document.pdf')
        target_path = os.path.join(doc_dir, filename)

        # Write uploaded bytes to disk
        with open(target_path, "wb") as f:
            f.write(pdf.getbuffer())

        size_kb = round(os.path.getsize(target_path) / 1024, 1)
        saved_info.append({
            "name": filename,
            "path": target_path,
            "size_kb": size_kb
        })

    return saved_info


def get_pdf_text_from_files(pdf_info_list):
    """Extract clean text from stored PDF files while preserving page numbers."""
    texts = []
    metadatas = []

    for item in pdf_info_list:
        file_path = item["path"]
        filename = item["name"]

        if not os.path.exists(file_path):
            continue

        with open(file_path, "rb") as f:
            pdf_reader = PdfReader(f)
            for page_number, page in enumerate(pdf_reader.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned_text = clean_extracted_text(raw_text)
                if not cleaned_text:
                    continue

                page_desc = get_page_description(cleaned_text)
                texts.append(cleaned_text)
                metadatas.append({
                    'source': filename,
                    'page_number': page_number,
                    'page_description': page_desc,
                })

    return texts, metadatas


def get_pdf_text(pdf_docs):
    """Extract and clean text from uploaded PDFs in-memory (backwards compatible)."""
    texts = []
    metadatas = []
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        filename = getattr(pdf, 'name', 'uploaded_pdf')
        for page_number, page in enumerate(pdf_reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned_text = clean_extracted_text(raw_text)
            if not cleaned_text:
                continue

            page_desc = get_page_description(cleaned_text)
            texts.append(cleaned_text)
            metadatas.append({
                'source': filename,
                'page_number': page_number,
                'page_description': page_desc,
            })
    return texts, metadatas


def get_text_chunks(texts, metadatas):
    """Split extracted text into overlapping chunks using RecursiveCharacterTextSplitter."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )
    chunk_texts = []
    chunk_metadatas = []

    for text, metadata in zip(texts, metadatas):
        if not text or not text.strip():
            continue
        chunks = text_splitter.split_text(text)
        for chunk in chunks:
            chunk_cleaned = chunk.strip()
            if chunk_cleaned:
                chunk_texts.append(chunk_cleaned)
                meta_copy = dict(metadata)
                meta_copy["snippet"] = get_chunk_snippet(chunk_cleaned)
                chunk_metadatas.append(meta_copy)

    return chunk_texts, chunk_metadatas


def get_vectorstore(text_chunks, chunk_metadatas):
    """Create a FAISS vectorstore from text chunks and metadata."""
    if not text_chunks:
        raise ValueError("No text chunks to embed")

    embeddings = get_embedding_model()
    vectorstore = FAISS.from_texts(
        texts=text_chunks,
        embedding=embeddings,
        metadatas=chunk_metadatas
    )
    return vectorstore


def get_conversation_chain(retriever):
    """Build a conversational retrieval chain with Gemini 2.5 Flash and in-depth prompt."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2,
        max_tokens=8192
    )

    memory = ConversationBufferMemory(
        memory_key='chat_history',
        return_messages=True,
        output_key='answer',
    )

    # Restore existing session memory if available
    if st.session_state.get("chat_history"):
        memory.chat_memory.messages = list(st.session_state.chat_history)

    combine_prompt = PromptTemplate(
        template=(
            "You are an expert AI document research analyst. Your goal is to provide comprehensive, "
            "accurate, and deeply analyzed answers strictly based on the provided document context.\n\n"
            "### Guidelines for Accuracy & Thorough Analysis:\n"
            "1. **Strict Grounding**: Base your statements entirely on the context. Never fabricate or hallucinate facts.\n"
            "2. **In-Depth & Detailed Analysis**: When explaining, comparing, or analyzing, provide thorough breakdowns "
            "with clear structure, paragraphs, and bullet points. Do not give shallow or overly brief answers unless specifically requested.\n"
            "3. **Preserve Specifics**: Explicitly mention relevant numbers, metrics, policy names, section headings, criteria, and definitions found in the context.\n"
            "4. **Synthesis Across Pages**: Connect and synthesize related findings across multiple pages or documents.\n"
            "5. **Limits of Available Information**: If the context partially covers a question, explain what is available and clearly identify what is missing.\n\n"
            "Document Context:\n{context}\n\n"
            "User Question: {question}\n\n"
            "Comprehensive Analysis & Answer:"
        ),
        input_variables=["context", "question"],
    )

    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        chain_type="stuff",
        return_source_documents=True,
        combine_docs_chain_kwargs={
            "prompt": combine_prompt,
            "document_variable_name": "context",
        },
    )

    return conversation_chain


def generate_chat_title_from_pdfs(pdf_names):
    """Generate a clean display title based on the uploaded PDF filename(s)."""
    if not pdf_names:
        return "New Chat"
    if len(pdf_names) == 1:
        return f"📄 {pdf_names[0]}"
    elif len(pdf_names) == 2:
        return f"📄 {pdf_names[0]}, {pdf_names[1]}"
    else:
        return f"📄 {pdf_names[0]} (+{len(pdf_names)-1} files)"


def load_chat(chat_id):
    """Load conversation history, PDF names, stored PDF info, and title for a chat ID."""
    file_path = os.path.join(CHAT_DIR, f"{chat_id}.json")

    if not os.path.exists(file_path):
        return [], "New Chat", [], []

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return [], "New Chat", [], []

    messages = []
    pdf_names = []
    pdf_info = []
    title = "New Chat"

    if isinstance(data, dict):
        msg_list = data.get("messages", [])
        pdf_names = data.get("pdf_names", [])
        pdf_info = data.get("pdf_info", [])
        title = data.get("title") or generate_chat_title_from_pdfs(pdf_names)
    else:
        msg_list = data
        title = "New Chat"
        for msg in data:
            if msg.get("role") == "user":
                title = msg.get("content", "")[:35]
                break

    # If pdf_info is missing but files exist in chats/<chat_id>_docs, populate it
    if not pdf_info:
        docs_dir = os.path.join(CHAT_DIR, f"{chat_id}_docs")
        if os.path.exists(docs_dir):
            for fname in os.listdir(docs_dir):
                fpath = os.path.join(docs_dir, fname)
                if os.path.isfile(fpath) and fname.lower().endswith(".pdf"):
                    pdf_info.append({
                        "name": fname,
                        "path": fpath,
                        "size_kb": round(os.path.getsize(fpath) / 1024, 1)
                    })
                    if fname not in pdf_names:
                        pdf_names.append(fname)

    for item in msg_list:
        if item.get("role") == "user":
            messages.append(HumanMessage(content=item.get("content", "")))
        else:
            messages.append(AIMessage(content=item.get("content", "")))

    return messages, title, pdf_names, pdf_info


def append_to_global_csv(pdf_names, role, message_content):
    """Log conversation turns with PDF name into the root chat_history.csv."""
    try:
        file_exists = os.path.exists(GLOBAL_CSV_PATH)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        pdf_str = ", ".join(pdf_names) if pdf_names else "General"

        with open(GLOBAL_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Timestamp", "PDF_Name", "Role", "Message"])
            writer.writerow([timestamp, pdf_str, role, message_content])
    except Exception:
        pass


def export_chat_as_csv(chat_history, pdf_names):
    """Generate a downloadable CSV string for the current conversation."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["PDF_Name", "Role", "Message"])
    pdf_str = ", ".join(pdf_names) if pdf_names else "Document"

    for msg in chat_history:
        role = "User" if getattr(msg, "type", "") == "human" else "Bot"
        writer.writerow([pdf_str, role, msg.content])

    return output.getvalue().encode("utf-8")


def save_chat_history(chat_history, chat_id, title=None, pdf_names=None, pdf_info=None):
    """Save chat messages along with stored PDF files info and PDF-based title."""
    file_path = os.path.join(CHAT_DIR, f"{chat_id}.json")

    data = []
    for msg in chat_history:
        role = "user" if getattr(msg, "type", "") == "human" else "bot"
        data.append({
            "role": role,
            "content": msg.content,
        })

    # Always prioritize PDF-based title
    if pdf_names:
        final_title = generate_chat_title_from_pdfs(pdf_names)
    elif title and title != "New Chat":
        final_title = title
    else:
        final_title = "New Chat"
        for msg in chat_history:
            if getattr(msg, "type", "") == "human":
                final_title = msg.content[:35]
                break

    final_data = {
        "title": final_title,
        "pdf_names": pdf_names or [],
        "pdf_info": pdf_info or [],
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "messages": data
    }

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(final_data, f, indent=4)


def handle_userinput(user_question):
    """Process user query, retrieve sources, format citations, and update chat history."""
    response = st.session_state.conversation({'question': user_question})

    relevant_docs = response.get('source_documents', [])
    if not relevant_docs and st.session_state.retriever:
        try:
            relevant_docs = st.session_state.retriever.invoke(user_question)
        except Exception:
            relevant_docs = []

    formatted_answer = format_answer_with_citations(
        response.get('answer', ''),
        relevant_docs
    )

    if response.get('chat_history'):
        for message in reversed(response['chat_history']):
            if getattr(message, 'type', None) == 'ai':
                message.content = formatted_answer
                break

    st.session_state.chat_history = response['chat_history']

    # Log to disk JSON
    save_chat_history(
        st.session_state.chat_history,
        st.session_state.chat_id,
        title=st.session_state.get("chat_title"),
        pdf_names=st.session_state.get("pdf_names"),
        pdf_info=st.session_state.get("pdf_info")
    )

    # Log to global CSV
    pdf_names = st.session_state.get("pdf_names", [])
    append_to_global_csv(pdf_names, "User", user_question)
    append_to_global_csv(pdf_names, "Bot", formatted_answer)


def get_all_chats():
    """Retrieve all saved chats with PDF-based titles."""
    chats = []

    for file in os.listdir(CHAT_DIR):
        if file.endswith(".json"):
            chat_id = file.replace(".json", "")
            file_path = os.path.join(CHAT_DIR, file)

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                if isinstance(data, dict):
                    pdf_names = data.get("pdf_names", [])
                    if pdf_names:
                        title = generate_chat_title_from_pdfs(pdf_names)
                    else:
                        title = data.get("title", "New Chat")
                else:
                    title = "New Chat"
                    for msg in data:
                        if msg.get("role") == "user":
                            title = msg.get("content", "")[:35]
                            break
            except Exception:
                title = "Saved Chat"

            chats.append((chat_id, title))

    return chats


def delete_chat(chat_id):
    """Delete chat JSON, stored PDF documents, and its saved FAISS vectorstore."""
    # 1. Remove JSON
    file_path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    if os.path.exists(file_path):
        os.remove(file_path)

    # 2. Remove stored PDF directory
    doc_dir = os.path.join(CHAT_DIR, f"{chat_id}_docs")
    if os.path.exists(doc_dir):
        shutil.rmtree(doc_dir, ignore_errors=True)

    # 3. Remove FAISS directory
    faiss_dir = os.path.join(CHAT_DIR, f"{chat_id}_faiss")
    if os.path.exists(faiss_dir):
        shutil.rmtree(faiss_dir, ignore_errors=True)


def load_chat_session(chat_id):
    """Switch active session to chat_id and restore vectorstore and stored PDFs."""
    st.session_state.chat_id = chat_id
    history, title, pdf_names, pdf_info = load_chat(chat_id)
    st.session_state.chat_history = history
    st.session_state.chat_title = title
    st.session_state.pdf_names = pdf_names
    st.session_state.pdf_info = pdf_info

    # Check if a saved vectorstore exists for this chat
    faiss_dir = os.path.join(CHAT_DIR, f"{chat_id}_faiss")
    if os.path.exists(faiss_dir):
        try:
            embeddings = get_embedding_model()
            vectorstore = FAISS.load_local(
                faiss_dir,
                embeddings,
                allow_dangerous_deserialization=True
            )
            st.session_state.retriever = vectorstore.as_retriever(
                search_kwargs={"k": 8}
            )
            st.session_state.conversation = get_conversation_chain(
                st.session_state.retriever
            )
        except Exception:
            st.session_state.retriever = None
            st.session_state.conversation = None
    else:
        st.session_state.retriever = None
        st.session_state.conversation = None


def main():
    load_dotenv()
    st.set_page_config(page_title="Chat with multiple PDFs", page_icon=":books:", layout="wide")
    st.write(css, unsafe_allow_html=True)

    # Session State Initialization
    if "chat_id" not in st.session_state:
        st.session_state.chat_id = str(uuid.uuid4())

    if "chat_title" not in st.session_state:
        st.session_state.chat_title = "New Chat"

    if "pdf_names" not in st.session_state:
        st.session_state.pdf_names = []

    if "pdf_info" not in st.session_state:
        st.session_state.pdf_info = []

    if "chat_history" not in st.session_state:
        history, title, pdf_names, pdf_info = load_chat(st.session_state.chat_id)
        st.session_state.chat_history = history
        st.session_state.chat_title = title
        st.session_state.pdf_names = pdf_names
        st.session_state.pdf_info = pdf_info

    if "conversation" not in st.session_state:
        st.session_state.conversation = None

    if "retriever" not in st.session_state:
        st.session_state.retriever = None

    # =========================
    # SIDEBAR
    # =========================
    with st.sidebar:
        # Button to start a fresh chat session
        if st.button("➕ New Chat", use_container_width=True, type="primary"):
            st.session_state.chat_id = str(uuid.uuid4())
            st.session_state.chat_history = []
            st.session_state.chat_title = "New Chat"
            st.session_state.pdf_names = []
            st.session_state.pdf_info = []
            st.session_state.conversation = None
            st.session_state.retriever = None
            st.rerun()

        st.subheader("💬 Your Chats")
        chats = get_all_chats()

        for chat_id, title in chats:
            col1, col2 = st.columns([5, 1])

            with col1:
                # Highlight active chat
                is_active = (st.session_state.chat_id == chat_id)
                btn_label = f"👉 {title}" if is_active else title
                if st.button(btn_label, key=f"chat_{chat_id}", use_container_width=True):
                    load_chat_session(chat_id)
                    st.rerun()

            with col2:
                if st.button("❌", key=f"delete_{chat_id}"):
                    delete_chat(chat_id)
                    if st.session_state.chat_id == chat_id:
                        st.session_state.chat_id = str(uuid.uuid4())
                        st.session_state.chat_history = []
                        st.session_state.chat_title = "New Chat"
                        st.session_state.pdf_names = []
                        st.session_state.pdf_info = []
                        st.session_state.conversation = None
                        st.session_state.retriever = None
                    st.rerun()

        st.divider()

        # =========================
        # STORED PDFS IN THIS CHAT
        # =========================
        if st.session_state.get("pdf_info"):
            st.subheader("📚 Saved Documents")
            for item in st.session_state.pdf_info:
                file_path = item.get("path")
                if file_path and os.path.exists(file_path):
                    try:
                        with open(file_path, "rb") as f:
                            file_data = f.read()
                        st.download_button(
                            label=f"⬇️ {item['name']} ({item.get('size_kb', 0)} KB)",
                            data=file_data,
                            file_name=item["name"],
                            mime="application/pdf",
                            key=f"dl_pdf_{item['name']}_{st.session_state.chat_id}",
                            use_container_width=True
                        )
                    except Exception:
                        st.caption(f"📄 {item['name']}")

            # Export Chat History Button
            if st.session_state.get("chat_history"):
                csv_bytes = export_chat_as_csv(
                    st.session_state.chat_history,
                    st.session_state.pdf_names
                )
                st.download_button(
                    label="📥 Export Chat History (CSV)",
                    data=csv_bytes,
                    file_name=f"chat_{st.session_state.chat_id[:8]}.csv",
                    mime="text/csv",
                    key=f"dl_csv_{st.session_state.chat_id}",
                    use_container_width=True
                )
            st.divider()

        # =========================
        # UPLOAD PDFS
        # =========================
        st.subheader("📄 Upload PDFs")
        pdf_docs = st.file_uploader(
            "Upload PDF documents for this chat",
            accept_multiple_files=True,
            type=["pdf"]
        )

        if st.button("Process PDFs", use_container_width=True):
            if not pdf_docs:
                st.warning("Please upload at least one PDF.")
            else:
                with st.spinner("Saving documents and building search index..."):
                    # 1. Permanently save uploaded PDF files to disk in chats/<chat_id>_docs/
                    saved_pdf_info = save_uploaded_pdfs_to_disk(
                        st.session_state.chat_id,
                        pdf_docs
                    )
                    pdf_names = [item["name"] for item in saved_pdf_info]

                    # 2. Extract text from the saved PDF files
                    texts, metadatas = get_pdf_text_from_files(saved_pdf_info)
                    text_chunks, chunk_metadatas = get_text_chunks(texts, metadatas)

                    if not text_chunks:
                        st.error(
                            "No text could be extracted from the uploaded PDFs. "
                            "They may be scanned/image-only PDFs, password-protected, "
                            "or contain no readable text."
                        )
                    else:
                        # 3. Create FAISS vectorstore
                        vectorstore = get_vectorstore(text_chunks, chunk_metadatas)

                        # 4. Persist FAISS index to chats/<chat_id>_faiss/
                        faiss_dir = os.path.join(CHAT_DIR, f"{st.session_state.chat_id}_faiss")
                        vectorstore.save_local(faiss_dir)

                        st.session_state.pdf_names = pdf_names
                        st.session_state.pdf_info = saved_pdf_info
                        st.session_state.chat_title = generate_chat_title_from_pdfs(pdf_names)
                        st.session_state.retriever = vectorstore.as_retriever(
                            search_kwargs={"k": 8}
                        )
                        st.session_state.conversation = get_conversation_chain(
                            st.session_state.retriever
                        )

                        # 5. Save chat metadata with PDF title and stored file references
                        save_chat_history(
                            st.session_state.chat_history,
                            st.session_state.chat_id,
                            title=st.session_state.chat_title,
                            pdf_names=st.session_state.pdf_names,
                            pdf_info=st.session_state.pdf_info
                        )

                        st.success(f"Stored & indexed {len(pdf_names)} PDF(s) ({len(text_chunks)} sections)!")
                        st.rerun()

    # =========================
    # MAIN CHAT UI
    # =========================
    st.header("Chat with multiple PDFs :books:")

    # Display active documents banner if loaded
    if st.session_state.get("pdf_names"):
        active_docs_str = ", ".join(st.session_state.pdf_names)
        st.info(f"📁 **Active Saved Document(s):** {active_docs_str}")
    elif not st.session_state.conversation:
        st.caption("👈 Upload and process your PDFs from the sidebar to start asking questions.")

    user_question = st.chat_input("Ask a question about your documents:")
    if user_question:
        if st.session_state.conversation:
            with st.spinner("Analyzing document context and generating answer..."):
                handle_userinput(user_question)
        else:
            st.warning("Please upload and process PDFs first, or select a saved chat.")

    # Render conversation messages
    for message in st.session_state.chat_history:
        if not hasattr(message, "content"):
            continue

        if getattr(message, "type", "") == "human":
            user_content = escape(message.content).replace("\n", "<br>")
            st.write(user_template.replace("{{MSG}}", user_content), unsafe_allow_html=True)
        else:
            bot_content = render_bot_message_content(message.content)
            st.write(bot_template.replace("{{MSG}}", bot_content), unsafe_allow_html=True)


if __name__ == '__main__':
    main()
