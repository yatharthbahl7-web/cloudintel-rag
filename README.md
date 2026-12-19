# CloudIntel — Multi-Source RAG Knowledge Assistant

![Python 3.12](https://img.shields.io/badge/Python-3.12-315C77) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-086C61) ![ChromaDB](https://img.shields.io/badge/Index-ChromaDB-334944) ![Groq](https://img.shields.io/badge/Generation-Groq-874123)

CloudIntel answers questions about AWS using a local index of a whitepaper, a user guide, a customer case study and a video transcript. Each accepted answer links to the retrieved passages that the model cited. Open a source card to inspect the excerpt, its cosine score and the original URL or PDF page.

[Open CloudIntel on Streamlit](https://yatharthbahl7-web-cloudintel-rag-app-mfmzry.streamlit.app)

![CloudIntel welcome screen with suggested questions and live index counts](assets/screenshots/welcome.png)

<details><summary>See a live Lambda answer with the PDF citation expanded</summary>

![Generated Lambda answer with the supporting whitepaper excerpt and page link](assets/screenshots/cited-answer.png)

</details>

## Run locally

Use Python 3.12. From the project root in PowerShell, create an environment and install the dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

On a fresh clone, copy `.env.example` to `.env` and set `GROQ_API_KEY` to your Groq credential. An existing environment variable also works. Embeddings run locally. The first build downloads the public sources and the pinned MiniLM encoder.

```powershell
.\.venv\Scripts\python -m scripts.build_index
.\.venv\Scripts\python -m streamlit run app.py
```

Open **http://127.0.0.1:8501**. On macOS or Linux use `.venv/bin/python` for the same commands. Source downloads are cached under `data/`. When a valid `chroma_db/` exists, the build command reports its count and reuses it. To test a fresh build separately, use `python -m scripts.build_index --output PATH_TO_NEW_DIRECTORY` in the activated environment. A completed new index is moved into place only after its record count is verified.

## Streamlit Community Cloud

Use `yatharthbahl7-web/cloudintel-rag`, branch `main` and entry point `app.py`. The hosted deployment uses Python 3.14. The requirements select compatible NumPy, pandas and Linux CPU PyTorch builds for that environment and for the local Python 3.12 setup. A fresh instance builds its index from the public sources. If YouTube declines the caption request, the sidebar shows the available sources and the app continues with the PDF and webpages.

Visitors can enter a Groq key for their own session. To provide generation through an operator-managed account, set `GROQ_API_KEY` in the app's Streamlit Secrets settings. [Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## What the assistant does

AWS information is spread across long PDFs, technical reference pages, customer stories and tutorials. CloudIntel gathers candidate passages across those formats and gives the reader a way to inspect the source of each answer.

- Start a session from a suggested question or the chat input. Each question uses its own retrieval context. Chat history stays in the current Streamlit session.
- Switch between similarity search and maximal marginal relevance (MMR), choose a source category, adjust the minimum similarity or change the number of results. The MMR slider controls the relevance–diversity trade-off.
- Expand a cited passage to inspect its source and similarity. PDF links open the physical page in supporting viewers.
- Questions without qualifying passages return a fallback before generation. Missing credentials, database problems and provider errors have separate feedback.

## Architecture

```mermaid
flowchart TD
    subgraph ingest["Build the knowledge base"]
        sources["AWS whitepaper · S3 guide<br/>Netflix case study · YouTube captions"]
        sources --> clean["Load and clean text<br/>Keep source URLs and PDF page numbers"]
        clean --> split["Split into 200-token chunks<br/>with 30-token overlap"]
        split --> embed["Encode chunks with MiniLM on CPU"]
        embed --> index[("ChromaDB<br/>Text, metadata and 384-dimensional vectors")]
    end

    subgraph search["Retrieve evidence for each question"]
        question["Question in Streamlit"] --> query["Encode question with MiniLM"]
        query --> nearest["Find nearest chunks<br/>Apply optional category filter"]
        nearest --> select["Apply cosine threshold<br/>Select by similarity or MMR"]
    end
    index --> nearest

    subgraph answer["Generate and check the answer"]
        prompt["LCEL prompt with the question<br/>and numbered excerpts"]
        prompt --> model["Groq · GPT-OSS 120B"]
        model --> check{"Complete answer with valid<br/>excerpt references?"}
        check -->|Yes| cited["Show answer and source cards<br/>with excerpts, URLs and PDF pages"]
        check -->|No| fallback["Show insufficient-evidence response"]
    end
    select -->|Passages selected| prompt
    select -->|No passages| fallback
```

| Layer | Implementation |
|---|---|
| Ingestion and inspection | PyPDFLoader, Beautiful Soup, YouTube Transcript API and pandas in the exploratory notebook |
| Chunking and embedding | LangChain recursive splitter, MiniLM tokenizer and local Hugging Face sentence encoder |
| Retrieval | Persistent Chroma HNSW index, NumPy cosine scoring and the notebook's custom MMR helper |
| Generation | LangChain Expression Language (LCEL) prompt composed with ChatGroq, using `openai/gpt-oss-120b` |
| Application | Streamlit session history, resource caching and document-level source cards |

## Corpus and index

| Source | Category | Parent documents | Chunks |
|---|---|---:|---:|
| Overview of Amazon Web Services | Whitepaper | 162 PDF pages | 698 |
| What is Amazon S3? | Documentation | 1 webpage | 49 |
| Netflix AWS Case Study | Case study | 1 webpage | 7 |
| Introduction to Amazon S3 | Tutorial | 1 transcript | 2 |
| **Total** | | **165** | **756** |

The local snapshot contains **55,979 words** before chunking. Cleaning normalizes whitespace and Unicode, removes selected website navigation lines, and skips empty or duplicate documents. Each chunk retains the parent ID, category, canonical URL, title, physical PDF page where applicable and its index within the document. Live source pages may change between builds.

The recursive splitter targets **200 tokens** with **30 tokens** of overlap using the MiniLM tokenizer. Paragraphs, line breaks, sentence endings and spaces form the split boundaries. The encoder is `sentence-transformers/all-MiniLM-L6-v2` at the revision in `cloudintel_config.py`. Its **384-dimensional** output vectors are normalized. A check across all 756 stored vectors found norms within 0.000001 of one.

## Retrieval, grounding and citations

The existing collection uses squared L2 distance. For unit vectors this is `2 − 2 × cosine_similarity`, so lower distance and higher cosine similarity agree. The application reports the dot-product cosine value. With the defaults it requests **20** candidates, removes scores below **0.40**, and uses MMR to choose up to **5** passages. MMR starts with the most relevant passage and discounts similarity to previously selected passages, using **0.7** as the relevance weight.

LCEL passes the question and numbered excerpts to Groq. The prompt asks for evidence-bound claims, a document reference for supporting passages and an explicit abstention for insufficient evidence. The validator recognizes ASCII and observed GPT-OSS citation forms, verifies the document number against the exact context order and constructs each source card from local metadata. It discards unverified line locators. Missing or invalid references and truncated completions produce a fallback.

## Evaluation

| Metric | Original notebook | Original-prompt replay | Corrected pipeline |
|---|---:|---:|---:|
| Source-category Hit@5 | 6/6 | 6/6 | 6/6 |
| In-domain answer rate | 2/6 | 1/6 | **6/6** |
| In-domain citation coverage | 2/6 | 1/6 | **6/6** |
| Out-of-domain rejection | 2/2 | 2/2 | **2/2** |
| Mean end-to-end latency, warm model | 0.54 s | 0.51 s | 0.53 s |

The replay reproduced the four reported false fallbacks. Groq returned relevant answers with markers such as `【1】` and `【1†L1-L7】`. The original regex recognized only `[1]`. Passing the **same six raw replay answers** through the corrected validator recovered all five parser rejections. A separate live run with the revised prompt produced the final column. Generation varies between runs.

A category hit indicates that at least one retrieved chunk came from an expected category. Citation coverage measures whether an in-domain answer has a valid source reference. Passage review found partial support for details in the EC2 and storage-class answers. These eight examples do not estimate general factual accuracy or production latency. [Per-question evidence review](evaluation/review.md) · [Original metrics](evaluation/performance_summary.csv) · [Corrected results](evaluation/current/results.csv)

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m scripts.evaluate
.\.venv\Scripts\python -m scripts.evaluate --baseline-replay
```

Evaluation uses the same eight questions and expected categories as the notebook. It loads the encoder before timing, retrieves once per question and saves results, metrics and a detailed local trace under `evaluation/current/` or `evaluation/baseline_replay/`. Each trace records candidate scores, selected excerpts, public model answer text, finish reason and validation outcome. API failures are reported separately. The original baseline CSVs remain available across reruns.

## Repository guide

| Path | Purpose |
|---|---|
| `CloudIntel.ipynb` | Original exploration, index checks, retrieval comparisons and a citation-aware example |
| `app.py`, `.streamlit/config.toml` | Local chat UI and theme |
| `cloudintel_config.py` | Model, local paths, source configuration and encoder loading |
| `cloudintel_store.py`, `cloudintel_retrieval.py` | Database access, corpus inventory, candidate scoring and MMR |
| `cloudintel_rag.py` | LCEL generation, abstention and citation validation |
| `scripts/build_index.py`, `scripts/evaluate.py` | Independent ingestion and evaluation entry points |
| `evaluation/`, `tests/`, `assets/screenshots/` | Original and current results, functional tests and genuine app previews |

## Questions to try

- What are the different Amazon S3 storage classes?
- How does Netflix use AWS infrastructure?
- What is AWS Lambda used for?
- What are the benefits of cloud computing?

## Limitations and next steps

The four-source corpus is a snapshot. Broad questions can retrieve navigation or table-of-contents text, and an excerpt may end before a list is complete. An expanded evaluation could label supporting chunk IDs and grade claim-to-passage support. Chat preserves prior turns for display. Follow-up questions should name the subject explicitly. Groq requires network access for generation, and fresh ingestion depends on source availability, including YouTube captions.

## Sources and acknowledgments

- AWS whitepaper. [Overview of Amazon Web Services](https://docs.aws.amazon.com/pdfs/whitepapers/latest/aws-overview/aws-overview.pdf)
- AWS user guide. [What is Amazon S3?](https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html)
- AWS customer story. [Netflix case study](https://aws.amazon.com/solutions/case-studies/netflix-case-study/)
- Tutorial transcript. [Introduction to Amazon S3](https://www.youtube.com/watch?v=ecv-19sYL3w)
- Local embedding model. [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- Original project inspiration. [Harsh Singhal's Retrieval Augmented Generation notebook on Kaggle](https://www.kaggle.com/code/harshsinghal/retrieval-augmented-generation-rag/notebook)
