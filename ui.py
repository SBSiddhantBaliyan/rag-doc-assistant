import streamlit as st
import requests

# FastAPI Backend base URL
API_URL = "http://localhost:8000/api"

st.set_page_config(
    page_title="RAG Doc Assistant",
    page_icon="🤖",
    layout="wide"
)

# -------------------------------------------------------------
# SIDEBAR: Knowledge Base Management
# -------------------------------------------------------------
with st.sidebar:
    st.header("📂 Knowledge Base")
    
    # 1. Ingest Documents Section
    st.subheader("Add Content")
    upload_files = st.file_uploader(
        "Upload Markdown or Text files", 
        type=["md", "txt", "html"], 
        accept_multiple_files=True
    )
    url_input = st.text_input("Or paste a URL (one at a time)")
    
    if st.button("Ingest Context", use_container_width=True):
        if not upload_files and not url_input:
            st.warning("Please provide a file or a URL.")
        else:
            with st.spinner("Chunking, embedding, and indexing..."):
                files_payload = [("files", (f.name, f.read(), f.type)) for f in upload_files] if upload_files else []
                data_payload = {"urls": url_input} if url_input else {"urls": ""}
                
                try:
                    response = requests.post(f"{API_URL}/ingest", files=files_payload, data=data_payload)
                    if response.status_code == 200:
                        res = response.json()
                        st.success(f"Success! Indexed {res['chunks_indexed']} chunks.")
                        st.rerun()
                    else:
                        st.error(f"Error: {response.text}")
                except Exception as e:
                    st.error(f"Could not connect to FastAPI server: {e}")

    st.divider()

    # 2. List Indexed Sources Section
    st.subheader("Currently Indexed Docs")
    try:
        doc_resp = requests.get(f"{API_URL}/documents")
        if doc_resp.status_code == 200:
            docs_data = doc_resp.json()
            if not docs_data["documents"]:
                st.info("No documents indexed yet.")
            else:
                for doc in docs_data["documents"]:
                    st.caption(f"📄 **{doc['source']}** ({doc['chunks']} chunks)")
                st.metric("Total Indexed Chunks", docs_data["total_chunks"])
    except Exception:
        st.caption("⚠️ Could not fetch indexed documents. Ensure FastAPI is running.")

# -------------------------------------------------------------
# MAIN VIEW: Chat Interface & Graph Trace
# -------------------------------------------------------------
st.title("🤖 Self-Corrective RAG Assistant")
st.caption("Powered by LangGraph, FastAPI, ChromaDB, and Groq")

# Initialize chat history session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display old messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "metadata" in msg:
            with st.expander("🔍 Graph Trace & Sources"):
                st.json(msg["metadata"])

# Handle new user input
if prompt := st.chat_input("Ask a question about the documentation..."):
    # Render user message
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Call FastAPI backend /query endpoint
    with st.chat_message("assistant"):
        with st.spinner("Graph routing in progress..."):
            try:
                response = requests.post(
                    f"{API_URL}/query", 
                    json={"question": prompt}
                )
                
                if response.status_code == 200:
                    data = response.json()
                    answer = data["answer"]
                    
                    # Extract graph trace metadata for visibility
                    graph_metadata = {
                        "Query Type Class": data["query_type"],
                        "Optimized Query rewrite": data["rewritten_query"],
                        "LangGraph Execution Path": data["route"],
                        "Evaluation Retry Passes": data["retries_used"],
                        "Retrieved Source Citations": data["sources"]
                    }
                    
                    # Render response
                    st.write(answer)
                    with st.expander("🔍 Graph Trace & Sources", expanded=True):
                        st.json(graph_metadata)
                        
                    # Save to chat history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer, 
                        "metadata": graph_metadata
                    })
                    
                else:
                    st.error(f"Error {response.status_code}: {response.text}")
                    
            except Exception as e:
                st.error(f"Failed to communicate with the RAG backend: {e}")