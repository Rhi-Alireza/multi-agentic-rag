### Build Index (Local Multi-Query & Reranking Retriever)

import logging
from typing import TypedDict, cast
from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain.retrievers import EnsembleRetriever, BM25Retriever
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from subgraph.graph_states import ResearcherState, QueryState
from utils.prompt import GENERATE_QUERIES_SYSTEM_PROMPT
from utils.utils import config

load_dotenv()

logger = logging.getLogger(__name__)

# Vector store configuration from config.yaml
VECTORSTORE_COLLECTION = config.get("retriever", {}).get("collection_name", "rag-chroma-local")
VECTORSTORE_DIRECTORY = config.get("retriever", {}).get("directory", "vector_db")
TOP_K = config.get("retriever", {}).get("top_k", 3)
TOP_K_COMPRESSION = config.get("retriever", {}).get("top_k_compression", 3)
ENSEMBLE_WEIGHTS = config.get("retriever", {}).get("ensemble_weights", [0.3, 0.3, 0.4])

def _setup_vectorstore() -> Chroma:
    """Set up and return the local Chroma vector store instance using nomic-embed-text."""
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return Chroma(
        collection_name=VECTORSTORE_COLLECTION,
        embedding_function=embeddings,
        persist_directory=VECTORSTORE_DIRECTORY
    )

def _load_documents(vectorstore: Chroma) -> list[Document]:
    """Load documents and metadata from the vector store."""
    all_data = vectorstore.get(include=["documents", "metadatas"])
    documents: list[Document] = []

    if all_data.get("documents"):
        for content, meta in zip(all_data["documents"], all_data["metadatas"]):
            if meta is None:
                meta = {}
            elif not isinstance(meta, dict):
                raise ValueError(f"Expected metadata to be a dict, but got {type(meta)}")

            documents.append(Document(page_content=content, metadata=meta))

    return documents

def _build_retrievers(documents: list[Document], vectorstore: Chroma):
    """Build ensemble retriever using BM25, similarity, and MMR."""
    retriever_vanilla = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K})
    retriever_mmr = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": TOP_K})
    
    retrievers = [retriever_vanilla, retriever_mmr]
    
    if documents:
        retriever_bm25 = BM25Retriever.from_documents(documents, search_kwargs={"k": TOP_K})
        retrievers.append(retriever_bm25)
    
    ensemble_retriever = EnsembleRetriever(
        retrievers=retrievers,
        weights=ENSEMBLE_WEIGHTS[:len(retrievers)],
    )

    return ensemble_retriever

vectorstore = _setup_vectorstore()
documents = _load_documents(vectorstore)
compression_retriever = _build_retrievers(documents, vectorstore)

async def generate_queries(
    state: ResearcherState, *, config: RunnableConfig
) -> dict[str, list[str]]:
    """Generate multiple search queries locally using Phi-3."""
    logger.info("---GENERATE QUERIES (Ollama Phi-3)---")
    model = ChatOllama(model="phi3", temperature=0)
    
    messages = [
        {"role": "system", "content": GENERATE_QUERIES_SYSTEM_PROMPT},
        {"role": "user", "content": f"Generate 2 search queries for: {state.get('question', '')}"},
    ]
    
    try:
        response = await model.ainvoke(messages)
        # Parse generated queries from Phi-3 response
        queries = [q.strip() for q in response.content.split("\n") if q.strip()]
        if not queries:
            queries = [state.get("question", "")]
    except Exception as e:
        logger.error(f"Error generating queries: {e}")
        queries = [state.get("question", "")]

    logger.info(f"Generated Queries: {queries}")
    return {"queries": queries}

async def retrieve_and_rerank_documents(
    state: QueryState, *, config: RunnableConfig
) -> dict[str, list[Document]]:
    """Retrieve documents using ensemble retriever."""
    logger.info("---RETRIEVING DOCUMENTS---")
    logger.info(f"Query: {state['query']}")

    response = compression_retriever.invoke(state["query"])
    return {"documents": response}

def retrieve_in_parallel(state: ResearcherState) -> list[Send]:
    """Create parallel retrieval tasks for each generated query."""
    queries = state.get("queries", [])
    return [
        Send("retrieve_and_rerank_documents", QueryState(query=query)) for query in queries
    ]

# Build Graph
builder = StateGraph(ResearcherState)
builder.add_node(generate_queries)
builder.add_node(retrieve_and_rerank_documents)
builder.add_edge(START, "generate_queries")
builder.add_conditional_edges(
    "generate_queries",
    retrieve_in_parallel,
    path_map=["retrieve_and_rerank_documents"],
)
builder.add_edge("retrieve_and_rerank_documents", END)
researcher_graph = builder.compile()