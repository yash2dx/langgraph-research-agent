import os
from functools import lru_cache
from dotenv import find_dotenv, load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pinecone import Pinecone

from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)


class Settings:
    openai_api_key: str = os.environ["OPENAI_API_KEY"]
    pinecone_api_key: str = os.environ["PINECONE_API_KEY"]
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "langgraph-research-agent")
    serpapi_key: str = os.environ["SERPAPI_KEY"]
    llm_model: str = os.getenv("LLM_MODEL", "gpt-6-luna")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    max_turns: int = int(os.getenv("MAX_TURNS", "6"))


settings = Settings()


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )


@lru_cache(maxsize=1)
def get_pinecone_index():
    pc = Pinecone(api_key=settings.pinecone_api_key)
    return pc.Index(settings.pinecone_index_name)


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        temperature=0,
        reasoning_effort="none",
    )
