"""Build the notebook's four-source knowledge base into a new directory."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unicodedata

from cloudintel_config import COLLECTION, DATABASE, NETFLIX, PDF, REVISION, ROOT, S3, VIDEO, load_encoder

NAVIGATION = set("""skip to main content|sign in|sign in to the console|contact us|cookie preferences|privacy|privacy notice|site terms|terms of use|give us feedback|did this page help you?|thanks for your feedback!|return to top|back to top|previous|next""".split("|"))


def clean(text, website=False):
    if website:
        text = "\n".join(line for line in text.splitlines() if line.strip().lower() not in NAVIGATION)
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r" *\n *", "\n", text)).strip()


def cached(path, fetch):
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        content = fetch()
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(content)
        Path(out.name).replace(path)
    return path


def source_documents(data, allow_missing_transcript=False):
    import requests
    from bs4 import BeautifulSoup
    from langchain_community.document_loaders import PyPDFLoader
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api import YouTubeTranscriptApiException

    def download(url):
        response = requests.get(url, headers={"User-Agent": "CloudIntel-Educational-RAG/1.0"}, timeout=60)
        response.raise_for_status()
        return response

    def download_pdf():
        content = download(PDF).content
        if not content.startswith(b"%PDF"):
            raise ValueError("AWS returned an invalid PDF.")
        return content

    pdf = cached(data / "pdfs/aws_overview.pdf", download_pdf)
    for i, doc in enumerate(PyPDFLoader(str(pdf), mode="page").lazy_load(), 1):
        yield doc.page_content, dict(doc_id=f"aws_overview_page_{i:03d}", title="Overview of Amazon Web Services",
                                     source_type="pdf", category="whitepaper", source=PDF, page_number=i)
    for url, slug, title, category in [(S3, "aws_s3_documentation", "What is Amazon S3?", "documentation"),
                                       (NETFLIX, "netflix_case_study", "Netflix AWS Case Study", "case_study")]:
        def fetch_html():
            response = download(url)
            response.encoding = response.apparent_encoding
            return response.text.encode("utf-8")
        html = cached(data / "web" / (slug + ".html"), fetch_html).read_text(encoding="utf-8")
        yield BeautifulSoup(html, "html.parser").get_text(), dict(doc_id=slug, title=title, source_type="website",
                                                               category=category, source=url, page_number=-1)
    def fetch_transcript():
        segments = YouTubeTranscriptApi().fetch(VIDEO, languages=["en"]).to_raw_data()
        return json.dumps(segments, ensure_ascii=False).encode("utf-8")
    try:
        path = cached(data / "transcripts/amazon_s3.json", fetch_transcript)
    except (YouTubeTranscriptApiException, requests.RequestException) as exc:
        if not allow_missing_transcript:
            raise
        print(f"YouTube captions unavailable ({type(exc).__name__}). Indexing PDF and web sources.")
        return
    segments = json.loads(path.read_text(encoding="utf-8"))
    yield " ".join(s["text"] for s in segments), dict(doc_id="youtube_"+VIDEO, title="Introduction to Amazon S3",
        source_type="youtube", category="tutorial", source="https://www.youtube.com/watch?v="+VIDEO,
        page_number=-1, video_id=VIDEO)


def build(target, data, allow_missing_transcript=False):
    import chromadb
    from chromadb.config import Settings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from transformers import AutoTokenizer

    encoder = load_encoder()
    tokenizer = AutoTokenizer.from_pretrained(encoder.model_name, revision=REVISION)

    def token_count(text):
        return len(tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))

    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30, length_function=token_count,
                                             separators=["\n\n", "\n", ". ", " ", ""], keep_separator="end")
    client = chromadb.PersistentClient(path=str(target), settings=Settings(anonymized_telemetry=False))
    collection = client.create_collection(COLLECTION, embedding_function=None)
    seen = set()
    counts = Counter()
    ids, texts, metadata = [], [], []
    for content, parent in source_documents(data, allow_missing_transcript):
        text = clean(content, parent["source_type"] == "website")
        if not text or text in seen:
            continue
        seen.add(text)
        counts[parent["category"]] += 1
        chunks = splitter.split_text(text)
        for i, chunk in enumerate(chunks, 1):
            cid = f"{parent['doc_id']}_chunk_{i:03d}"
            ids.append(cid)
            texts.append(chunk)
            metadata.append(dict(parent, word_count=len(text.split()), char_count=len(text), chunk_id=cid,
                                 chunk_index=i, total_chunks=len(chunks), chunk_tokens=token_count(chunk),
                                 chunk_words=len(chunk.split()), chunk_characters=len(chunk)))
    required = {"whitepaper", "documentation", "case_study"}
    if not allow_missing_transcript:
        required.add("tutorial")
    if not required.issubset(counts):
        raise ValueError("At least one source yielded no documents.")
    for start in range(0, len(ids), 64):
        batch = slice(start, start + 64)
        collection.add(ids=ids[batch], documents=texts[batch], metadatas=metadata[batch],
                       embeddings=encoder.embed_documents(texts[batch]))
    if collection.count() != len(ids):
        raise RuntimeError("Stored record count differs from the chunk count.")
    print(f"Indexed {len(ids)} chunks from {len(seen)} documents. {dict(counts)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATABASE)
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--allow-missing-transcript", action="store_true",
                        help="Continue with PDF and web sources if YouTube refuses the caption request.")
    parser.add_argument("--stage", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage:
        build(output, args.data, args.allow_missing_transcript)
        return
    if output.exists():
        from cloudintel_store import open_collection
        print(f"Reusing {open_collection(output).count()} indexed chunks in {output}.")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "index"
        command = [sys.executable, "-m", "scripts.build_index", "--stage", "--output", str(staged),
                   "--data", str(args.data.resolve())]
        if args.allow_missing_transcript:
            command.append("--allow-missing-transcript")
        subprocess.run(command, cwd=ROOT, check=True)
        staged.rename(output)


if __name__ == "__main__":
    main()
