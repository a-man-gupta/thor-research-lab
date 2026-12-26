"""Persistent scientific knowledge stack for thor-research-lab."""

from thor_lab.knowledge.connectors import (
    LiteratureConnectors,
    LiteraturePaper,
    deduplicate_papers,
    parse_arxiv_atom,
    reconstruct_openalex_abstract,
)
from thor_lab.knowledge.embeddings import VECTOR_DIM, EmbedRerankClient
from thor_lab.knowledge.ingestion import (
    DocumentIngestionPipeline,
    chunk_markdown,
    parse_bibtex_entries,
    parse_grobid_tei,
)
from thor_lab.knowledge.neo4j_store import Neo4jKnowledgeGraph
from thor_lab.knowledge.qdrant_store import Passage, QdrantKnowledgeStore
from thor_lab.knowledge.retrieval import HybridRetriever, RetrievalBundle

__all__ = [
    "VECTOR_DIM",
    "DocumentIngestionPipeline",
    "EmbedRerankClient",
    "HybridRetriever",
    "LiteratureConnectors",
    "LiteraturePaper",
    "Neo4jKnowledgeGraph",
    "Passage",
    "QdrantKnowledgeStore",
    "RetrievalBundle",
    "chunk_markdown",
    "deduplicate_papers",
    "parse_arxiv_atom",
    "parse_bibtex_entries",
    "parse_grobid_tei",
    "reconstruct_openalex_abstract",
]
