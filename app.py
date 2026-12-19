"""Streamlit entry point for CloudIntel."""
from time import perf_counter

import streamlit as st

from cloudintel_config import DATABASE, groq_key
from cloudintel_store import Search, inventory, open_collection

st.set_page_config(page_title="CloudIntel · AWS knowledge assistant", page_icon="☁", layout="centered")
st.markdown("""
<style>
.block-container {max-width: 60rem; padding-top: 3.5rem; padding-bottom: 3rem}
[data-testid="stMain"] h1 {font-family: Georgia, serif; font-weight: 500; letter-spacing: -.04em; line-height: 1.08}
[data-testid="stSidebar"] .block-container {padding-top: 2rem}
[data-testid="stSidebar"] {border-right: 1px solid #d6e1db}
.stButton button {border: 1px solid #c8d6d0; border-radius: .55rem; text-align: left}
.stButton button:hover {border-color: #086c61; color: #086c61}
[data-testid="stChatMessage"] {border-radius: .7rem}
.brand {display:flex; gap:.6rem; align-items:center; font-size:1.48rem; font-weight:700;
        color:#173c39; margin-bottom:1.5rem; letter-spacing:-.04em}
.brand span {display:inline-grid;place-items:center;background:#0b665b;color:#fff;
             border-radius:9px;width:2rem;height:2rem;font-size:1.1rem}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def database(path):
    if not (path / "chroma.sqlite3").exists():
        # Streamlit Community Cloud starts from a clean Git checkout.
        import subprocess
        import sys
        from cloudintel_config import ROOT

        with st.spinner("Building the AWS knowledge base for this instance…"):
            subprocess.run([sys.executable, "-m", "scripts.build_index", "--output", str(path),
                            "--allow-missing-transcript"], cwd=ROOT, check=True)
    coll = open_collection(path)
    return coll, inventory(coll)


@st.cache_resource(show_spinner=False)
def encoder():
    from cloudintel_config import load_encoder
    return load_encoder()


@st.cache_resource(show_spinner=False)
def generator(key):
    from cloudintel_rag import make_chain
    return make_chain(key)


def show_response(response):
    if response["status"] == "error":
        st.error(response["answer"])
        return
    st.markdown(response["answer"])
    if response["status"] in {"invalid_citations", "truncated"}:
        st.caption("The generated response could not be verified.")
    for source in response["sources"]:
        page = f" · PDF p. {source['page']}" if source["page"] > 0 else ""
        with st.expander(f"[{source['reference']}] {source['title']}{page}"):
            st.caption(f"{source['category'].replace('_',' ').title()} · Cosine similarity {source['similarity']:.3f}")
            st.write(source["excerpt"])
            url = source["url"] + (f"#page={source['page']}" if source["page"] > 0 else "")
            st.link_button("Open original source", url)
    st.caption(f"{response['latency']:.2f} s · {response['strategy']}")


st.session_state.setdefault("messages", [])
try:
    collection, stats = database(DATABASE)
except Exception as exc:
    st.title("CloudIntel")
    st.error(f"Knowledge base unavailable. {exc}")
    st.code("python -m scripts.build_index")
    st.stop()

with st.sidebar:
    st.markdown('<div class="brand"><span>☁</span> CloudIntel</div>', unsafe_allow_html=True)
    key = groq_key()
    if not key:
        key = st.text_input("Groq API key", type="password",
                            help="Used for this browser session to request answers from Groq.")
    if st.button("New conversation", use_container_width=True, disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.subheader("Knowledge base")
    st.caption("Connected · Local ChromaDB")
    if "tutorial" not in stats["categories"]:
        st.caption("Video captions were unavailable during indexing. PDF and web sources are searchable.")
    for column, label in zip(st.columns(3), ("Sources", "Documents", "Chunks")):
        column.metric(label, stats[label.lower()])
    with st.expander("Source categories"):
        for category, count in stats["categories"].items():
            st.write(f"{category.replace('_',' ').title()} · {count} chunks")
    with st.expander("Retrieval settings"):
        mode = st.selectbox("Search method", ["mmr", "similarity"], format_func=lambda m: "MMR" if m == "mmr" else "Similarity")
        k = st.slider("Results", 1, 10, 5)
        threshold = st.slider("Minimum similarity", 0.0, 1.0, 0.4, 0.05)
        category = st.selectbox("Source category", [None, *stats["categories"]],
                                format_func=lambda c: c.replace("_"," ").title() if c else "All categories")
        weight = st.slider("MMR relevance weight", 0.0, 1.0, 0.7, 0.05,
                           disabled=mode != "mmr", help="Higher values favor relevance. Lower values favor diversity.")
    settings = Search(k=k, strategy=mode, threshold=threshold, category=category, lambda_mult=weight)

question = None
if not st.session_state.messages:
    st.title("Explore the AWS knowledge base")
    st.write("Ask about AWS services, cloud architecture, or the Netflix case study. Follow each citation back to the passage behind the answer.")
    st.divider()
    st.subheader("Suggested questions")
    suggestions = ["What are the different Amazon S3 storage classes?", "How does Netflix use AWS infrastructure?",
                   "What is AWS Lambda used for?", "What are the benefits of cloud computing?"]
    cols = st.columns(2)
    for i, suggestion in enumerate(suggestions):
        if cols[i % 2].button(suggestion, use_container_width=True):
            question = suggestion
else:
    st.title("CloudIntel")
    for exchange in st.session_state.messages:
        with st.chat_message("user"):
            st.write(exchange["question"])
        with st.chat_message("assistant"):
            show_response(exchange["response"])

typed = st.chat_input("Ask a question about AWS…")
question = (typed or question or "").strip()
if question:
    from cloudintel_rag import ask
    start = perf_counter()
    with st.spinner("Searching sources and checking citations…"):
        try:
            if not key:
                raise ValueError("Enter your Groq API key in the sidebar and submit the question again.")
            # Keep visitor credentials out of the process-wide resource cache.
            from cloudintel_rag import make_chain
            chain = generator(key) if groq_key() else make_chain(key)
            result = ask(question, collection, encoder(), chain, settings)
        except ValueError as exc:
            result = {"status": "error", "answer": str(exc), "sources": []}
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            explanations = {401: "Groq rejected the API key.", 403: "Groq denied access to this model.",
                            429: "Groq's rate limit was reached. Please try again shortly."}
            explanation = explanations.get(status, "Check model availability, the network connection and the local index, then try again.")
            result = {"status": "error", "answer": f"{explanation} ({type(exc).__name__})", "sources": []}
    result.pop("raw_answer", None)
    result.update(latency=perf_counter()-start, strategy=mode.upper() if mode == "mmr" else "Similarity")
    st.session_state.messages.append({"question": question, "response": result})
    st.rerun()
