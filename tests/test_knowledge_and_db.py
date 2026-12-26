"""Tests for Workstream C: DB layer, ingestion, connectors, and hybrid retriever."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

from thor_lab.config import Settings
from thor_lab.db.repository import LabRepository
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
    parse_grobid_tei,
)
from thor_lab.knowledge.neo4j_store import Neo4jKnowledgeGraph
from thor_lab.knowledge.qdrant_store import Passage, QdrantKnowledgeStore
from thor_lab.knowledge.retrieval import HybridRetriever, RetrievalBundle


def _make_settings(tmp_path: Path, allow_internet: bool = True) -> Settings:
    return Settings(
        thor_data_dir=tmp_path,
        postgres_url="postgresql+psycopg://bad:bad@127.0.0.1:1/nonexistent",
        sqlite_fallback_path=tmp_path / "fallback.db",
        embed_url="http://127.0.0.1:1",
        qdrant_url="http://127.0.0.1:1",
        neo4j_uri="bolt://127.0.0.1:1",
        grobid_url="http://127.0.0.1:1",
        allow_internet_literature=allow_internet,
    )


# ---------------------------------------------------------------------------
# 1. SQLAlchemy Models & LabRepository CRUD
# ---------------------------------------------------------------------------
def test_repository_full_crud_in_memory(tmp_path: Path) -> None:
    repo = LabRepository(database_url="sqlite:///:memory:")

    # Missions
    m1 = repo.create_mission(
        title="Control Barrier Functions for Quadrupeds",
        objective="Verify robust CBF margins under bounded actuator delay.",
        domain="robotics_control",
        max_iterations=8,
        config_json={"dt": 0.01},
    )
    assert m1["status"] == "queued"
    assert m1["domain"] == "robotics_control"
    assert repo.get_mission(m1["id"])["title"] == m1["title"]

    updated = repo.update_mission_status(
        m1["id"],
        status="running",
        current_iteration=2,
        final_report_md="# Interim Report",
    )
    assert updated is not None
    assert updated["status"] == "running"
    assert updated["current_iteration"] == 2
    assert updated["final_report_md"] == "# Interim Report"
    assert len(repo.list_missions(status="running")) == 1
    assert len(repo.list_missions(status="completed")) == 0

    # Loop iterations
    it1 = repo.log_iteration(
        m1["id"],
        iteration=1,
        node_name="literature_review",
        summary="Collected 12 papers on discrete-time CBFs.",
        state_json={"papers_found": 12},
    )
    it2 = repo.log_iteration(
        m1["id"],
        iteration=2,
        node_name="experiment_runner",
        summary="Ran actuator-delay sweep.",
        state_json={"runs": 2},
    )
    iters = repo.list_iterations(m1["id"])
    assert [i["id"] for i in iters] == [it1["id"], it2["id"]]

    # Experiments (success + failed)
    exp_ok = repo.record_experiment(
        m1["id"],
        iteration=2,
        title="CBF delay 10ms",
        success=True,
        exit_code=0,
        execution_mode="docker",
        duration_sec=4.25,
        code_sha256="abc123",
        git_commit="deadbeef",
        artifact_dir=str(tmp_path / "exp1"),
        params_json={"delay_ms": 10},
        metrics_json={"min_barrier": 0.14},
        stdout_tail="converged",
        stderr_tail="",
        plot_paths_json=["barrier_margin.png"],
    )
    exp_fail = repo.record_experiment(
        m1["id"],
        iteration=2,
        title="CBF delay 80ms diverged",
        success=False,
        exit_code=1,
        execution_mode="docker",
        duration_sec=1.9,
        code_sha256="def456",
        artifact_dir=str(tmp_path / "exp2"),
        params_json={"delay_ms": 80},
        metrics_json={"min_barrier": -0.42},
        stderr_tail="QP infeasible at t=1.42s",
    )
    assert exp_ok["success"] is True
    assert exp_fail["success"] is False
    assert len(repo.list_experiments(mission_id=m1["id"])) == 2
    failed = repo.list_experiments(mission_id=m1["id"], only_failed=True)
    assert len(failed) == 1
    assert failed[0]["id"] == exp_fail["id"]

    # Claims
    c1 = repo.record_claim(
        m1["id"],
        statement="Discrete CBF remains feasible up to 25ms delay.",
        status="computational_result",
        iteration=2,
        confidence=0.88,
        provenance_json=[exp_ok["id"]],
        verified=True,
        critique_notes="Verified over 50 random initial states.",
    )
    c2 = repo.record_claim(
        m1["id"],
        statement="Adaptive gain scheduling may recover feasibility at 80ms.",
        status="hypothesis",
        iteration=2,
        confidence=0.45,
    )
    assert len(repo.list_claims(mission_id=m1["id"])) == 2
    comp_claims = repo.list_claims(mission_id=m1["id"], status="computational_result")
    assert len(comp_claims) == 1
    assert comp_claims[0]["id"] == c1["id"]
    assert c2["verified"] is False

    # Papers upsert (insert + merge update)
    p1 = repo.upsert_paper(
        {
            "id": "arxiv:2401.12345",
            "title": "Robust Discrete-Time Control Barrier Functions",
            "authors": ["Alice Smith", "Bob Jones"],
            "year": 2024,
            "venue": "IEEE TAC",
            "abstract": "Short abstract.",
            "source": "arxiv",
            "citations": ["doi:10.1109/tac.2019.001"],
        }
    )
    p1_updated = repo.upsert_paper(
        {
            "id": "arxiv:2401.12345",
            "title": "Robust Discrete-Time Control Barrier Functions",
            "abstract": "Longer updated abstract with full theorem details.",
            "pdf_path": "/tmp/2401.12345.pdf",
            "citations": ["doi:10.1109/tac.2020.002"],
        }
    )
    assert p1["id"] == p1_updated["id"]
    assert p1_updated["pdf_path"] == "/tmp/2401.12345.pdf"
    assert len(p1_updated["citations_json"]) == 2
    assert len(repo.list_papers()) == 1

    # Approvals
    ap = repo.create_approval(
        m1["id"],
        iteration=2,
        action_type="run_long_benchmark",
        description="Approve 30-minute parameter sweep on Thor GPU.",
        payload_json={"estimated_minutes": 30},
    )
    assert ap["decision"] == "pending"
    assert len(repo.list_approvals(mission_id=m1["id"], decision="pending")) == 1

    decided = repo.decide_approval(
        ap["id"], decision="approved", reviewer_note="Proceed within 98 GiB cap."
    )
    assert decided is not None
    assert decided["decision"] == "approved"
    assert decided["decided_at"] is not None
    assert decided["reviewer_note"] == "Proceed within 98 GiB cap."
    assert len(repo.list_approvals(mission_id=m1["id"], decision="pending")) == 0

    repo.close()


def test_repository_postgres_fallback_to_sqlite(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    repo = LabRepository(settings=settings)
    assert repo.is_fallback_sqlite is True
    assert (tmp_path / "fallback.db").exists()
    m = repo.create_mission(title="Fallback Test", objective="Check SQLite fallback.")
    assert repo.get_mission(m["id"]) is not None
    repo.close()


# ---------------------------------------------------------------------------
# 2. Embeddings, Qdrant, and Neo4j Offline Fallbacks
# ---------------------------------------------------------------------------
def test_embeddings_qdrant_and_neo4j_offline_fallbacks(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    embedder = EmbedRerankClient(settings=settings, offline=True)
    vecs = embedder.embed(["Model predictive control for biped locomotion"])
    assert len(vecs) == 1
    assert len(vecs[0]) == VECTOR_DIM

    sparse = embedder.sparse_weights("Model predictive control barrier function")
    assert len(sparse) >= 4
    assert all(isinstance(k, int) and v > 0 for k, v in sparse.items())

    store = QdrantKnowledgeStore(settings=settings, embedder=embedder, force_memory=True)
    assert store.status()["degraded"] is True
    store.upsert_passages(
        [
            Passage(
                id="p1",
                text="Model predictive control with control barrier functions ensures safety.",
                paper_id="arxiv:2401.00001",
                section="Safety",
                domain="robotics_control",
            ),
            Passage(
                id="p2",
                text="Low-rank adaptation (LoRA) reduces fine-tuning memory in transformers.",
                paper_id="arxiv:2401.00002",
                section="Methods",
                domain="ml_cs_math",
            ),
        ]
    )
    hits = store.search(
        "control barrier functions safety",
        top_k=5,
        filters={"domain": "robotics_control"},
    )
    assert len(hits) == 1
    assert hits[0]["id"] == "p1"
    assert hits[0]["degraded"] is True

    graph = Neo4jKnowledgeGraph(settings=settings, force_memory=True)
    assert graph.status()["degraded"] is True
    graph.upsert_paper_graph(
        paper_id="arxiv:2401.00001",
        title="Safe MPC via Control Barrier Functions",
        year=2024,
        concepts=["Control Barrier Functions", "Safety Guarantees"],
        methods=["MPC"],
        citations=["doi:10.1109/tac.2019.001"],
    )
    graph.upsert_claim_edge(
        claim_id="claim-1",
        statement="CBF-MPC prevents collision under 15ms delay",
        status="computational_result",
        mission_id="mission-1",
        experiment_id="exp-1",
        paper_ids=["arxiv:2401.00001"],
        relation="VERIFIED_BY",
    )
    rels = graph.expand_neighborhood(["control barrier"], max_hops=2, limit=20)
    assert any(r["relation"] == "DISCUSSES" for r in rels)
    assert any(r["relation"] == "CITES" for r in rels)


# ---------------------------------------------------------------------------
# 3. DocumentIngestionPipeline (GROBID TEI-XML, Markdown Note, Zotero BibTeX & SQLite)
# ---------------------------------------------------------------------------
SAMPLE_GROBID_TEI = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <titleStmt>
        <title level="a" type="main">Lyapunov-Guided Speculative Decoding on Edge GPUs</title>
      </titleStmt>
      <publicationStmt>
        <date type="published" when="2025-04-12">2025</date>
      </publicationStmt>
      <sourceDesc>
        <biblStruct>
          <analytic>
            <title level="a" type="main">Lyapunov-Guided Speculative Decoding on Edge GPUs</title>
            <author>
              <persName><forename type="first">Ada</forename><surname>Lovelace</surname></persName>
            </author>
            <author>
              <persName><forename type="first">Alan</forename><surname>Turing</surname></persName>
            </author>
            <idno type="DOI">10.1000/thor.2025.001</idno>
          </analytic>
          <monogr>
            <title level="j">Journal of Edge AI Systems</title>
            <imprint><date when="2025">2025</date></imprint>
          </monogr>
        </biblStruct>
      </sourceDesc>
    </fileDesc>
    <profileDesc>
      <abstract>
        <p>We analyze speculative decoding acceptance bounds under NVFP4 quantization.</p>
      </abstract>
    </profileDesc>
  </teiHeader>
  <text>
    <body>
      <div>
        <head>1. Formulation</head>
        <p>Let alpha denote the draft token acceptance probability.</p>
      </div>
    </body>
    <back>
      <div type="references">
        <listBibl>
          <biblStruct>
            <analytic>
              <title level="a">Fast Inference from Transformers via Speculative Decoding</title>
              <idno type="arXiv">arXiv:2211.17192</idno>
            </analytic>
            <monogr><imprint><date when="2023">2023</date></imprint></monogr>
          </biblStruct>
          <biblStruct>
            <analytic>
              <title level="a">FP4 Quantization for Large Language Models</title>
              <idno type="DOI">10.1000/fp4.2024.99</idno>
            </analytic>
            <monogr><imprint><date when="2024">2024</date></imprint></monogr>
          </biblStruct>
        </listBibl>
      </div>
    </back>
  </text>
</TEI>
"""


def test_grobid_tei_parsing_and_ingestion_pipeline(tmp_path: Path) -> None:
    parsed = parse_grobid_tei(SAMPLE_GROBID_TEI)
    assert parsed["title"] == "Lyapunov-Guided Speculative Decoding on Edge GPUs"
    assert parsed["authors"] == ["Ada Lovelace", "Alan Turing"]
    assert parsed["year"] == 2025
    assert parsed["venue"] == "Journal of Edge AI Systems"
    assert parsed["doi"] == "10.1000/thor.2025.001"
    assert "NVFP4" in parsed["abstract"]
    assert "arxiv:2211.17192" in parsed["citations"]
    assert "doi:10.1000/fp4.2024.99" in parsed["citations"]

    # Equation-aware Markdown chunking
    md_note = (
        "# Stability Analysis\n\n"
        "We monitor the discrete Lyapunov decrease condition:\n\n"
        "$$\nV(x_{k+1}) - V(x_k) \\le -\\gamma \\|x_k\\|^2\n$$\n\n"
        "## Failed Experiment Lesson\n\n"
        "Setting step size dt=0.1s caused numerical instability in RK4 integration.\n"
    )
    chunks = chunk_markdown(md_note, max_chars=220, overlap_chars=40)
    assert len(chunks) >= 2
    eq_chunks = [c for _, c in chunks if "V(x_{k+1})" in c]
    assert len(eq_chunks) >= 1
    assert eq_chunks[0].count("$$") == 2  # Equation block kept intact

    settings = _make_settings(tmp_path)
    repo = LabRepository(database_url="sqlite:///:memory:")
    embedder = EmbedRerankClient(settings=settings, offline=True)
    qdrant = QdrantKnowledgeStore(settings=settings, embedder=embedder, force_memory=True)
    neo4j = Neo4jKnowledgeGraph(settings=settings, force_memory=True)
    pipeline = DocumentIngestionPipeline(settings=settings, repo=repo, qdrant=qdrant, neo4j=neo4j)

    # Ingest Markdown research note
    n_chunks = pipeline.ingest_research_note(
        mission_id="m-note-1",
        title="RK4 Instability Note",
        markdown_text=md_note,
        domain="robotics_control",
    )
    assert n_chunks >= 2

    # Ingest BibTeX Zotero export
    bib_file = tmp_path / "library.bib"
    bib_file.write_text(
        """
        @article{ames2019cbf,
          title = {Control Barrier Functions: Theory and Applications},
          author = {Ames, Aaron D. and Coogan, Samuel and Egerstedt, Magnus},
          journal = {European Control Conference},
          year = {2019},
          doi = {10.23919/ECC.2019.8796030},
          abstract = {A tutorial on control barrier functions for safety-critical control.}
        }
        @misc{nvfp4paper,
          title = {NVFP4 Quantization on Blackwell},
          author = {Jane Doe and John Roe},
          year = {2025},
          eprint = {2501.00042},
          abstract = {Block-scaled 4-bit floating point inference for large MoE models.}
        }
        """,
        encoding="utf-8",
    )
    bib_count = pipeline.ingest_zotero_bibtex(bib_file, domain="robotics_control")
    assert bib_count == 2
    assert repo.get_paper("doi:10.23919/ECC.2019.8796030") is not None
    assert repo.get_paper("arxiv:2501.00042") is not None

    # Ingest Zotero SQLite safely (read-only temp copy)
    zotero_dir = tmp_path / "zotero"
    zotero_dir.mkdir()
    zdb = zotero_dir / "zotero.sqlite"
    conn = sqlite3.connect(zdb)
    conn.executescript(
        """
        CREATE TABLE items (itemID INTEGER PRIMARY KEY, key TEXT);
        CREATE TABLE deletedItems (itemID INTEGER PRIMARY KEY);
        CREATE TABLE fields (fieldID INTEGER PRIMARY KEY, fieldName TEXT);
        CREATE TABLE itemDataValues (valueID INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE itemData (itemID INTEGER, fieldID INTEGER, valueID INTEGER);
        CREATE TABLE creators (creatorID INTEGER PRIMARY KEY, firstName TEXT, lastName TEXT);
        CREATE TABLE itemCreators (itemID INTEGER, creatorID INTEGER, orderIndex INTEGER);
        CREATE TABLE itemAttachments (
            itemID INTEGER, parentItemID INTEGER, contentType TEXT, path TEXT
        );

        INSERT INTO items VALUES (1, 'ZKEY0001');
        INSERT INTO fields VALUES (1, 'title'), (2, 'date'), (3, 'abstractNote'), (4, 'DOI');
        INSERT INTO itemDataValues VALUES
            (1, 'Convex Optimization for Trajectory Planning'),
            (2, '2024-05-01'),
            (3, 'Sequential convex programming with guaranteed convergence.'),
            (4, '10.1000/zotero.traj.2024');
        INSERT INTO itemData VALUES (1, 1, 1), (1, 2, 2), (1, 3, 3), (1, 4, 4);
        INSERT INTO creators VALUES (1, 'Stephen', 'Boyd');
        INSERT INTO itemCreators VALUES (1, 1, 0);
        """
    )
    conn.commit()
    conn.close()

    synced = pipeline.sync_zotero_sqlite(zotero_dir, domain="robotics_control")
    assert synced == 1
    assert repo.get_paper("doi:10.1000/zotero.traj.2024") is not None
    repo.close()


# ---------------------------------------------------------------------------
# 4. LiteratureConnectors (arXiv XML, OpenAlex inverted index, dedup, cache)
# ---------------------------------------------------------------------------
SAMPLE_ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2402.09999v2</id>
    <published>2024-02-15T18:00:00Z</published>
    <title>Sparse Mixture of Experts Quantization</title>
    <summary>We study NVFP4 quantization for sparse MoE models on edge accelerators.</summary>
    <author><name>Grace Hopper</name></author>
    <link rel="alternate" type="text/html" href="http://arxiv.org/abs/2402.09999v2" />
    <link title="pdf" rel="related" type="application/pdf"
          href="http://arxiv.org/pdf/2402.09999v2" />
    <arxiv:primary_category term="cs.LG" />
  </entry>
</feed>
"""


class _FakeResponse:
    def __init__(self, *, text: str = "", json_data: Any = None) -> None:
        self.text = text
        self._json = json_data

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self._json


class _FakeAsyncHttpClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> _FakeResponse:
        self.calls.append(url)
        if "export.arxiv.org" in url:
            return _FakeResponse(text=SAMPLE_ARXIV_ATOM)
        if "api.openalex.org" in url:
            return _FakeResponse(
                json_data={
                    "results": [
                        {
                            "id": "https://openalex.org/W123456",
                            "doi": "https://doi.org/10.1000/moe.2024",
                            "title": "Sparse Mixture of Experts Quantization",
                            "publication_year": 2024,
                            "authorships": [{"author": {"display_name": "Grace Hopper"}}],
                            "abstract_inverted_index": {
                                "Quantizing": [0],
                                "MoE": [1],
                                "models": [2],
                                "saves": [3],
                                "memory.": [4],
                            },
                            "primary_location": {
                                "source": {"display_name": "NeurIPS"},
                                "pdf_url": "https://example.org/moe.pdf",
                            },
                            "referenced_works": ["https://openalex.org/W999"],
                        }
                    ]
                }
            )
        if "semanticscholar.org" in url:
            return _FakeResponse(
                json_data={
                    "data": [
                        {
                            "paperId": "s2abc",
                            "externalIds": {"DOI": "10.1000/new.paper.2025"},
                            "title": "Control-Theoretic Speculative Decoding",
                            "authors": [{"name": "Claude Shannon"}],
                            "year": 2025,
                            "venue": "ICML",
                            "abstract": "Feedback control improves draft token acceptance.",
                            "url": "https://semanticscholar.org/paper/s2abc",
                        }
                    ]
                }
            )
        if "api.crossref.org" in url:
            return _FakeResponse(json_data={"message": {"items": []}})
        return _FakeResponse(json_data={})


def test_literature_connectors_parsing_dedup_and_cache(tmp_path: Path) -> None:
    # OpenAlex inverted-index reconstruction
    abstract = reconstruct_openalex_abstract(
        {"Jetson": [0], "Thor": [1], "enables": [2], "fast": [3], "inference.": [4]}
    )
    assert abstract == "Jetson Thor enables fast inference."

    # arXiv Atom parsing
    arxiv_papers = parse_arxiv_atom(SAMPLE_ARXIV_ATOM)
    assert len(arxiv_papers) == 1
    assert arxiv_papers[0].canonical_id == "arxiv:2402.09999"
    assert arxiv_papers[0].authors == ["Grace Hopper"]
    assert arxiv_papers[0].year == 2024

    # Deduplication by normalized title
    deduped = deduplicate_papers(
        [
            LiteraturePaper(
                canonical_id="arxiv:2402.09999",
                title="Sparse Mixture of Experts Quantization",
                source="arxiv",
                abstract="Short.",
            ),
            LiteraturePaper(
                canonical_id="doi:10.1000/moe.2024",
                title="Sparse Mixture-of-Experts Quantization!",
                source="openalex",
                abstract="Much longer detailed abstract from OpenAlex.",
                citations=["openalex:W999"],
            ),
        ]
    )
    assert len(deduped) == 1
    assert "OpenAlex" in deduped[0].abstract
    assert deduped[0].citations == ["openalex:W999"]

    # End-to-end async search_all + disk caching
    settings = _make_settings(tmp_path, allow_internet=True)
    fake_http = _FakeAsyncHttpClient()
    connectors = LiteratureConnectors(
        settings=settings,
        min_interval_sec=0.0,
        http_client=fake_http,
    )

    first = asyncio.run(connectors.search_all("MoE quantization", max_per_source=5))
    assert len(first) == 2  # arXiv + OpenAlex deduped into 1, plus Semantic Scholar
    calls_after_first = len(fake_http.calls)
    assert calls_after_first == 4

    # Second identical call hits disk cache with zero new HTTP requests
    second = asyncio.run(connectors.search_all("MoE quantization", max_per_source=5))
    assert len(second) == 2
    assert len(fake_http.calls) == calls_after_first

    # Respects allow_internet_literature=False on uncached query
    offline_settings = _make_settings(tmp_path, allow_internet=False)
    offline_connectors = LiteratureConnectors(
        settings=offline_settings,
        min_interval_sec=0.0,
        http_client=fake_http,
    )
    blocked = asyncio.run(offline_connectors.search_all("uncached brand new topic"))
    assert blocked == []
    assert len(fake_http.calls) == calls_after_first


# ---------------------------------------------------------------------------
# 5. HybridRetriever End-to-End (Explicitly Surfacing Failed Experiments)
# ---------------------------------------------------------------------------
def test_hybrid_retriever_surfaces_failed_experiments(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    repo = LabRepository(database_url="sqlite:///:memory:")
    embedder = EmbedRerankClient(settings=settings, offline=True)
    qdrant = QdrantKnowledgeStore(settings=settings, embedder=embedder, force_memory=True)
    neo4j = Neo4jKnowledgeGraph(settings=settings, force_memory=True)

    mission = repo.create_mission(
        title="Quadruped MPC Safety",
        objective="Prevent actuator saturation while maintaining CBF safety.",
        domain="robotics_control",
    )
    ok_exp = repo.record_experiment(
        mission["id"],
        iteration=1,
        title="CBF-MPC with slack penalty 100",
        success=True,
        exit_code=0,
        metrics_json={"safety_margin": 0.12},
        stdout_tail="QP solved in 1.2ms",
    )
    bad_exp = repo.record_experiment(
        mission["id"],
        iteration=1,
        title="CBF-MPC without slack variable",
        success=False,
        exit_code=1,
        stderr_tail="OSQP primal infeasible due to torque saturation",
    )
    claim = repo.record_claim(
        mission["id"],
        statement="Adding slack penalty prevents OSQP infeasibility under torque saturation.",
        status="computational_result",
        iteration=1,
        confidence=0.91,
        provenance_json=[ok_exp["id"], bad_exp["id"]],
        verified=True,
    )

    qdrant.upsert_passages(
        [
            Passage(
                id="p-cbf-1",
                text=(
                    "Soft control barrier functions introduce a slack variable to "
                    "guarantee QP feasibility under torque saturation."
                ),
                paper_id="arxiv:2403.11111",
                mission_id=mission["id"],
                section="Soft CBF",
                domain="robotics_control",
            ),
            Passage(
                id="p-other-1",
                text="Transformer KV-cache compression reduces memory bandwidth on Jetson Thor.",
                paper_id="arxiv:2403.22222",
                section="KV Cache",
                domain="ml_cs_math",
            ),
        ]
    )
    neo4j.upsert_paper_graph(
        paper_id="arxiv:2403.11111",
        title="Soft Control Barrier Functions under Actuator Saturation",
        year=2024,
        concepts=["Torque Saturation", "Soft CBF"],
        methods=["MPC", "OSQP"],
        citations=["doi:10.23919/ECC.2019.8796030"],
    )
    neo4j.upsert_claim_edge(
        claim_id=claim["id"],
        statement=claim["statement"],
        status=claim["status"],
        mission_id=mission["id"],
        experiment_id=ok_exp["id"],
        paper_ids=["arxiv:2403.11111"],
    )

    retriever = HybridRetriever(
        settings=settings,
        repo=repo,
        qdrant=qdrant,
        neo4j=neo4j,
        embedder=embedder,
    )
    bundle = asyncio.run(
        retriever.retrieve(
            "control barrier function torque saturation QP feasibility",
            domain="robotics_control",
            top_k=5,
        )
    )

    assert isinstance(bundle, RetrievalBundle)
    assert len(bundle.passages) == 1
    assert bundle.passages[0]["id"] == "p-cbf-1"
    assert "rerank_score" in bundle.passages[0]
    assert len(bundle.graph_relations) >= 1
    assert len(bundle.prior_experiments) == 1
    assert bundle.prior_experiments[0]["id"] == ok_exp["id"]
    assert len(bundle.failed_experiments) == 1
    assert bundle.failed_experiments[0]["id"] == bad_exp["id"]
    assert bundle.failed_experiments[0]["success"] is False
    assert len(bundle.prior_claims) == 1
    assert bundle.prior_claims[0]["id"] == claim["id"]

    repo.close()
