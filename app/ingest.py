import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from typing import List

import pandas as pd
import requests
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import ServerlessSpec, Pinecone
from tqdm import tqdm

from app.config import get_embeddings, settings

ARXIV_NAMESPACE = "{http://www.w3.org/2005/Atom}"


def extract_from_arxiv(
    search_query: str = "cat:cs.AI",
    max_results: int = 20,
    json_file_path: str = "files/arxiv_dataset.json",
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(json_file_path) or ".", exist_ok=True)
    url = (
        f"https://export.arxiv.org/api/query"
        f"?search_query={search_query}&max_results={max_results}"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    root = ET.fromstring(response.content)

    papers = []
    for entry in root.findall(f"{ARXIV_NAMESPACE}entry"):
        title = entry.find(f"{ARXIV_NAMESPACE}title").text.strip()
        summary = entry.find(f"{ARXIV_NAMESPACE}summary").text.strip()
        authors = [
            author.find(f"{ARXIV_NAMESPACE}name").text
            for author in entry.findall(f"{ARXIV_NAMESPACE}author")
        ]
        paper_url = entry.find(f"{ARXIV_NAMESPACE}id").text
        arxiv_id = paper_url.split("/")[-1]
        pdf_link = next(
            (
                link.attrib["href"]
                for link in entry.findall(f"{ARXIV_NAMESPACE}link")
                if link.attrib.get("title") == "pdf"
            ),
            None,
        )
        papers.append(
            {
                "title": title,
                "summary": summary,
                "authors": authors,
                "arxiv_id": arxiv_id,
                "url": paper_url,
                "pdf_link": pdf_link,
            }
        )

    with open(json_file_path, "w", encoding="utf-8") as f:
        json.dump(papers, f, ensure_ascii=False, indent=4)

    return pd.DataFrame(papers)


def download_pdfs(df: pd.DataFrame, download_folder: str = "files") -> pd.DataFrame:
    os.makedirs(download_folder, exist_ok=True)
    pdf_file_names: List[str | None] = []

    for _, row in df.iterrows():
        pdf_link = row.get("pdf_link")
        if not pdf_link:
            pdf_file_names.append(None)
            continue
        try:
            response = requests.get(pdf_link, timeout=60)
            response.raise_for_status()
            file_name = os.path.join(download_folder, f"{row['arxiv_id']}.pdf")
            with open(file_name, "wb") as f:
                f.write(response.content)
            pdf_file_names.append(file_name)
        except requests.exceptions.RequestException as exc:
            print(f"Failed to download {pdf_link}: {exc}")
            pdf_file_names.append(None)

    df = df.copy()
    df["pdf_file_name"] = pdf_file_names
    return df


def expand_df(df: pd.DataFrame, chunk_size: int = 512, chunk_overlap: int = 64) -> pd.DataFrame:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    expanded_rows = []

    for _, row in df.iterrows():
        pdf_path = row.get("pdf_file_name")
        if not pdf_path or not os.path.exists(pdf_path):
            continue
        try:
            pages = PyPDFLoader(pdf_path).load()
            chunks = splitter.split_documents(pages)
        except Exception as exc:
            print(f"Error processing {pdf_path}: {exc}")
            continue

        for i, chunk in enumerate(chunks):
            expanded_rows.append(
                {
                    "id": f"{row['arxiv_id']}#{i}",
                    "title": row["title"],
                    "summary": row["summary"],
                    "authors": row["authors"],
                    "arxiv_id": row["arxiv_id"],
                    "url": row["url"],
                    "chunk": chunk.page_content,
                    "prechunk_id": "" if i == 0 else f"{row['arxiv_id']}#{i - 1}",
                    "postchunk_id": ""
                    if i == len(chunks) - 1
                    else f"{row['arxiv_id']}#{i + 1}",
                }
            )

    return pd.DataFrame(expanded_rows)


def ensure_index_and_upsert(expanded_df: pd.DataFrame, batch_size: int = 64) -> None:
    embeddings = get_embeddings()
    dims = len(embeddings.embed_query("dimension probe"))

    pc = Pinecone(api_key=settings.pinecone_api_key)
    index_name = settings.pinecone_index_name

    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=dims,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)

    index = pc.Index(index_name)
    records = expanded_df.to_dict(orient="records")

    for i in tqdm(range(0, len(records), batch_size), desc="Upserting to Pinecone"):
        batch = records[i : i + batch_size]
        ids = [r["id"] for r in batch]
        texts = [r["chunk"] for r in batch]
        vectors = embeddings.embed_documents(texts)
        metadata = [
            {
                "arxiv_id": r["arxiv_id"],
                "title": r["title"],
                "chunk": r["chunk"],
            }
            for r in batch
        ]
        index.upsert(vectors=zip(ids, vectors, metadata))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest ArXiv papers into Pinecone.")
    parser.add_argument("--query", default="cat:cs.AI")
    parser.add_argument("--max-results", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    df = extract_from_arxiv(search_query=args.query, max_results=args.max_results)
    df = download_pdfs(df)
    expanded = expand_df(df)
    ensure_index_and_upsert(expanded, batch_size=args.batch_size)
    print(f"Ingested {len(expanded)} chunks into '{settings.pinecone_index_name}'.")


if __name__ == "__main__":
    main()
