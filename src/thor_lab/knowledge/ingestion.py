"""Document ingestion pipeline for PDFs, GROBID TEI-XML, Zotero, and lab notes."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as DefusedET

from thor_lab.config import Settings, get_settings
from thor_lab.db.repository import LabRepository
from thor_lab.knowledge.neo4j_store import Neo4jKnowledgeGraph
from thor_lab.knowledge.qdrant_store import Passage, QdrantKnowledgeStore

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

try:
    from lxml import etree as LxmlET
except ImportError:  # pragma: no cover
    LxmlET = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_TEI_NS = "http://www.tei-c.org/ns/1.0"
_TEI = f"{{{_TEI_NS}}}"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5}(?:v\d+)?|[a-z-]+(?:\.[A-Z]{2})?/\d{7})")

_METHOD_KEYWORDS: tuple[str, ...] = (
    "transformer",
    "diffusion",
    "mpc",
    "model predictive control",
    "lqr",
    "kalman filter",
    "ekf",
    "ukf",
    "control barrier function",
    "cbf",
    "lyapunov",
    "reinforcement learning",
    "ppo",
    "sac",
    "ddpg",
    "q-learning",
    "lora",
    "quantization",
    "nvfp4",
    "fp8",
    "speculative decoding",
    "convex optimization",
    "sdp",
    "milp",
    "gradient descent",
    "adamw",
    "monte carlo",
    "variational inference",
    "bayesian optimization",
    "slam",
    "pid",
    "h-infinity",
)


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _elem_text(elem: Any) -> str:
    if elem is None:
        return ""
    return _collapse_ws("".join(elem.itertext()))


def parse_grobid_tei(tei_xml: str) -> dict[str, Any]:
    """Parse GROBID TEI-XML into structured metadata, sections, and citations."""
    if not tei_xml or not tei_xml.strip():
        return {
            "title": "",
            "authors": [],
            "year": None,
            "venue": None,
            "doi": None,
            "arxiv_id": None,
            "abstract": "",
            "sections": [],
            "citations": [],
            "citation_records": [],
        }

    if LxmlET is not None:
        parser = LxmlET.XMLParser(
            recover=True,
            remove_comments=True,
            resolve_entities=False,
            no_network=True,
        )
        root = LxmlET.fromstring(tei_xml.encode("utf-8"), parser=parser)
    else:
        root = DefusedET.fromstring(tei_xml)

    def _find(parent: Any, path: str) -> Any:
        namespaced = "/".join(
            f"{_TEI}{part}" if part and not part.startswith(("{", ".", "@")) else part
            for part in path.split("/")
        )
        return parent.find(namespaced)

    def _findall(parent: Any, path: str) -> list[Any]:
        namespaced = "/".join(
            f"{_TEI}{part}" if part and not part.startswith(("{", ".", "@")) else part
            for part in path.split("/")
        )
        return list(parent.findall(namespaced))

    # Title
    title = ""
    title_el = _find(root, "teiHeader/fileDesc/titleStmt/title")
    if title_el is not None:
        title = _elem_text(title_el)
    if not title:
        analytic_title = _find(root, "teiHeader/fileDesc/sourceDesc/biblStruct/analytic/title")
        title = _elem_text(analytic_title)

    # Authors
    authors: list[str] = []
    for author_el in _findall(root, "teiHeader/fileDesc/sourceDesc/biblStruct/analytic/author"):
        pers = _find(author_el, "persName")
        if pers is not None:
            forenames = [_elem_text(fn) for fn in _findall(pers, "forename")]
            surname = _elem_text(_find(pers, "surname"))
            full = _collapse_ws(" ".join([*forenames, surname]))
            if full:
                authors.append(full)

    # Year
    year: int | None = None
    for date_path in (
        "teiHeader/fileDesc/publicationStmt/date",
        "teiHeader/fileDesc/sourceDesc/biblStruct/monogr/imprint/date",
    ):
        date_el = _find(root, date_path)
        if date_el is not None:
            raw_date = date_el.attrib.get("when") or _elem_text(date_el)
            match = _YEAR_RE.search(raw_date or "")
            if match:
                year = int(match.group(1))
                break

    # Venue
    venue_el = _find(root, "teiHeader/fileDesc/sourceDesc/biblStruct/monogr/title")
    venue = _elem_text(venue_el) or None

    # Identifiers (DOI / arXiv)
    doi: str | None = None
    arxiv_id: str | None = None
    bibl = _find(root, "teiHeader/fileDesc/sourceDesc/biblStruct")
    if bibl is not None:
        for idno in bibl.iter(f"{_TEI}idno"):
            id_type = (idno.attrib.get("type") or "").strip().lower()
            val = _elem_text(idno)
            if not val:
                continue
            if id_type == "doi" and not doi:
                doi = val.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
            elif id_type == "arxiv" and not arxiv_id:
                m = _ARXIV_ID_RE.search(val)
                arxiv_id = m.group(1) if m else val.removeprefix("arXiv:")

    # Abstract
    abstract_el = _find(root, "teiHeader/profileDesc/abstract")
    abstract = _elem_text(abstract_el)

    # Body sections
    sections: list[tuple[str, str]] = []
    body_el = _find(root, "text/body")
    if body_el is not None:
        for div in _findall(body_el, "div"):
            head = _elem_text(_find(div, "head")) or "Body"
            parts = [_elem_text(p) for p in _findall(div, "p")]
            formulas = [_elem_text(f) for f in _findall(div, "formula")]
            content = "\n\n".join(p for p in [*parts, *formulas] if p)
            if content:
                sections.append((head, content))

    # Bibliography / citations
    citations: list[str] = []
    citation_records: list[dict[str, Any]] = []
    back_el = _find(root, "text/back")
    if back_el is not None:
        for ref_bibl in back_el.iter(f"{_TEI}biblStruct"):
            ref_title = ""
            for tpath in ("analytic/title", "monogr/title"):
                tel = _find(ref_bibl, tpath)
                if tel is not None and _elem_text(tel):
                    ref_title = _elem_text(tel)
                    break

            ref_doi: str | None = None
            ref_arxiv: str | None = None
            for idno in ref_bibl.iter(f"{_TEI}idno"):
                itype = (idno.attrib.get("type") or "").strip().lower()
                ival = _elem_text(idno)
                if itype == "doi" and ival:
                    ref_doi = ival
                elif itype == "arxiv" and ival:
                    m = _ARXIV_ID_RE.search(ival)
                    ref_arxiv = m.group(1) if m else ival

            ref_year: int | None = None
            ref_date = _find(ref_bibl, "monogr/imprint/date")
            if ref_date is not None:
                m = _YEAR_RE.search(ref_date.attrib.get("when") or _elem_text(ref_date))
                if m:
                    ref_year = int(m.group(1))

            canonical_ref = (
                f"doi:{ref_doi}" if ref_doi else (f"arxiv:{ref_arxiv}" if ref_arxiv else ref_title)
            )
            if canonical_ref:
                citations.append(canonical_ref)
                citation_records.append(
                    {
                        "id": canonical_ref,
                        "title": ref_title,
                        "doi": ref_doi,
                        "arxiv_id": ref_arxiv,
                        "year": ref_year,
                    }
                )

    return {
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "abstract": abstract,
        "sections": sections,
        "citations": list(dict.fromkeys(citations)),
        "citation_records": citation_records,
    }


def _split_atomic_blocks(section_text: str) -> list[str]:
    """Split section text into paragraphs while keeping equations and tables atomic."""
    lines = section_text.splitlines()
    blocks: list[str] = []
    buf: list[str] = []
    in_math_dollar = False
    in_math_env: str | None = None
    in_table = False

    def flush() -> None:
        if buf:
            text = "\n".join(buf).strip()
            if text:
                blocks.append(text)
            buf.clear()

    env_start_re = re.compile(r"\\begin\{(equation\*?|align\*?|gather\*?|multline\*?)\}")

    for line in lines:
        stripped = line.strip()

        if in_math_dollar:
            buf.append(line)
            if "$$" in stripped:
                in_math_dollar = False
                flush()
            continue

        if in_math_env is not None:
            buf.append(line)
            if f"\\end{{{in_math_env}}}" in stripped:
                in_math_env = None
                flush()
            continue

        # Detect start of $$...$$ block
        if stripped.startswith("$$"):
            flush()
            buf.append(line)
            if stripped.count("$$") >= 2 and len(stripped) > 2:
                flush()
            else:
                in_math_dollar = True
            continue

        # Detect start of LaTeX math environment
        env_match = env_start_re.search(stripped)
        if env_match:
            flush()
            env_name = env_match.group(1)
            buf.append(line)
            if f"\\end{{{env_name}}}" in stripped:
                flush()
            else:
                in_math_env = env_name
            continue

        # Keep Markdown table rows together
        is_table_line = stripped.startswith("|") and stripped.endswith("|")
        if is_table_line:
            if not in_table:
                flush()
                in_table = True
            buf.append(line)
            continue
        elif in_table:
            in_table = False
            flush()

        if not stripped:
            flush()
            continue

        buf.append(line)

    flush()
    return blocks


def chunk_markdown(
    text: str,
    max_chars: int = 1200,
    overlap_chars: int = 200,
) -> list[tuple[str, str]]:
    """Chunk Markdown preserving section headings and equation/table boundaries."""
    if not text or not text.strip():
        return []

    sections: list[tuple[str, list[str]]] = []
    current_section = "Introduction"
    current_lines: list[str] = []

    for line in text.splitlines():
        heading_match = _HEADING_RE.match(line.strip())
        if heading_match:
            if current_lines:
                sections.append((current_section, current_lines))
                current_lines = []
            current_section = heading_match.group(2).strip()
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_section, current_lines))

    chunks: list[tuple[str, str]] = []
    for sec_name, sec_lines in sections:
        blocks = _split_atomic_blocks("\n".join(sec_lines))
        if not blocks:
            continue

        current_blocks: list[str] = []
        current_len = 0

        for block in blocks:
            block_len = len(block)
            if current_blocks and current_len + block_len + 2 > max_chars:
                chunk_text = "\n\n".join(current_blocks).strip()
                if chunk_text:
                    chunks.append((sec_name, chunk_text))

                # Build overlap tail from trailing blocks
                overlap_buf: list[str] = []
                overlap_len = 0
                for prev in reversed(current_blocks):
                    if overlap_len + len(prev) <= overlap_chars or not overlap_buf:
                        if len(prev) <= max(overlap_chars * 2, 400):
                            overlap_buf.insert(0, prev)
                            overlap_len += len(prev)
                        else:
                            overlap_buf.insert(0, prev[-overlap_chars:])
                            overlap_len += overlap_chars
                        if overlap_len >= overlap_chars:
                            break
                current_blocks = overlap_buf
                current_len = sum(len(b) for b in current_blocks)

            # If a single plain paragraph (non-equation) exceeds max_chars, slice cleanly
            if (
                block_len > max_chars
                and not block.startswith("$$")
                and "\\begin{" not in block
                and not block.startswith("|")
            ):
                if current_blocks:
                    chunks.append((sec_name, "\n\n".join(current_blocks).strip()))
                    current_blocks = []
                    current_len = 0
                start = 0
                step = max(1, max_chars - overlap_chars)
                while start < block_len:
                    piece = block[start : start + max_chars].strip()
                    if piece:
                        chunks.append((sec_name, piece))
                    if start + max_chars >= block_len:
                        break
                    start += step
                continue

            current_blocks.append(block)
            current_len += block_len + 2

        if current_blocks:
            tail = "\n\n".join(current_blocks).strip()
            if tail:
                chunks.append((sec_name, tail))

    return chunks


def _extract_concepts_and_methods(
    text: str, title: str = "", sections: list[str] | None = None
) -> tuple[list[str], list[str]]:
    """Extract lightweight concepts and methods for Neo4j graph enrichment."""
    lower = f"{title}\n{text}".lower()
    methods: list[str] = []
    for kw in _METHOD_KEYWORDS:
        if kw in lower:
            methods.append(kw)

    concepts: list[str] = []
    for sec in sections or []:
        cleaned = sec.strip()
        if cleaned and cleaned.lower() not in {
            "introduction",
            "abstract",
            "conclusion",
            "conclusions",
            "references",
            "body",
            "appendix",
            "acknowledgments",
        }:
            concepts.append(cleaned)

    # Add salient multi-word capitalized phrases from title
    if title:
        for phrase in re.findall(r"\b[A-Z][a-zA-Z0-9-]+(?:\s+[A-Z][a-zA-Z0-9-]+){1,3}\b", title):
            if len(phrase) >= 5:
                concepts.append(phrase)

    return list(dict.fromkeys(concepts))[:12], list(dict.fromkeys(methods))[:12]


def _clean_bibtex_value(raw: str) -> str:
    value = raw.strip()
    if (value.startswith("{") and value.endswith("}")) or (
        value.startswith('"') and value.endswith('"')
    ):
        value = value[1:-1]
    value = value.replace("{", "").replace("}", "")
    return _collapse_ws(value)


def parse_bibtex_entries(bib_text: str) -> list[dict[str, Any]]:
    """Parse BibTeX entries into normalized dictionaries without external deps."""
    entries: list[dict[str, Any]] = []
    pos = 0
    n = len(bib_text)

    while pos < n:
        at = bib_text.find("@", pos)
        if at == -1:
            break
        brace_open = bib_text.find("{", at)
        if brace_open == -1:
            break
        entry_type = bib_text[at + 1 : brace_open].strip().lower()
        if entry_type in ("comment", "preamble", "string"):
            pos = brace_open + 1
            continue

        # Find balanced closing brace
        depth = 0
        end = brace_open
        while end < n:
            ch = bib_text[end]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            end += 1

        body = bib_text[brace_open + 1 : end]
        pos = end + 1

        comma = body.find(",")
        if comma == -1:
            continue
        cite_key = body[:comma].strip()
        fields_str = body[comma + 1 :]

        fields: dict[str, str] = {}
        idx = 0
        flen = len(fields_str)
        while idx < flen:
            while idx < flen and fields_str[idx] in " \t\r\n,":
                idx += 1
            if idx >= flen:
                break
            eq = fields_str.find("=", idx)
            if eq == -1:
                break
            key = fields_str[idx:eq].strip().lower()
            idx = eq + 1
            while idx < flen and fields_str[idx] in " \t\r\n":
                idx += 1
            if idx >= flen:
                break

            if fields_str[idx] == "{":
                v_start = idx
                v_depth = 0
                while idx < flen:
                    if fields_str[idx] == "{":
                        v_depth += 1
                    elif fields_str[idx] == "}":
                        v_depth -= 1
                        if v_depth == 0:
                            idx += 1
                            break
                    idx += 1
                raw_val = fields_str[v_start:idx]
            elif fields_str[idx] == '"':
                v_start = idx
                idx += 1
                while idx < flen:
                    if fields_str[idx] == '"' and fields_str[idx - 1] != "\\":
                        idx += 1
                        break
                    idx += 1
                raw_val = fields_str[v_start:idx]
            else:
                v_start = idx
                while idx < flen and fields_str[idx] not in ",\r\n":
                    idx += 1
                raw_val = fields_str[v_start:idx]

            fields[key] = _clean_bibtex_value(raw_val)

        if not fields:
            continue

        doi = fields.get("doi")
        eprint = fields.get("eprint")
        if doi:
            canonical_id = f"doi:{doi.removeprefix('https://doi.org/').strip()}"
        elif eprint:
            canonical_id = f"arxiv:{eprint.removeprefix('arXiv:').strip()}"
        else:
            canonical_id = f"zotero:{cite_key}"

        raw_authors = fields.get("author", "")
        authors = [a.strip() for a in re.split(r"\s+and\s+", raw_authors) if a.strip()]
        year_match = _YEAR_RE.search(fields.get("year", ""))
        year = int(year_match.group(1)) if year_match else None

        pdf_path: str | None = None
        file_field = fields.get("file", "")
        if file_field:
            for item in file_field.split(";"):
                parts = item.split(":")
                candidate = parts[1] if len(parts) >= 2 and parts[1] else parts[0]
                candidate = candidate.strip()
                if candidate.lower().endswith(".pdf"):
                    pdf_path = candidate
                    break

        entries.append(
            {
                "id": canonical_id,
                "cite_key": cite_key,
                "title": fields.get("title") or cite_key,
                "authors": authors,
                "year": year,
                "venue": fields.get("journal") or fields.get("booktitle") or None,
                "abstract": fields.get("abstract", ""),
                "source": "zotero",
                "pdf_path": pdf_path,
                "citations": [],
            }
        )

    return entries


class DocumentIngestionPipeline:
    """Ingests PDFs, GROBID TEI-XML, Zotero libraries, and lab Markdown notes."""

    def __init__(
        self,
        settings: Settings | None = None,
        repo: LabRepository | None = None,
        qdrant: QdrantKnowledgeStore | None = None,
        neo4j: Neo4jKnowledgeGraph | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo = repo or LabRepository(settings=self.settings)
        self.qdrant = qdrant or QdrantKnowledgeStore(settings=self.settings)
        self.neo4j = neo4j or Neo4jKnowledgeGraph(settings=self.settings)

    def _extract_pdf_markdown(self, pdf_path: Path) -> tuple[str, str]:
        """Extract Markdown text using Docling -> pypdf -> plain text fallback."""
        # 1. Try Docling when installed
        try:
            from docling.document_converter import DocumentConverter  # type: ignore

            converter = DocumentConverter()
            result = converter.convert(str(pdf_path))
            md = result.document.export_to_markdown()
            if md and md.strip():
                return md, "docling"
        except Exception as exc:
            logger.debug("Docling extraction unavailable or failed (%s).", exc)

        # 2. Try pypdf when installed
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(pdf_path))
            pages = [page.extract_text() or "" for page in reader.pages]
            joined = "\n\n".join(p.strip() for p in pages if p.strip())
            if joined:
                return joined, "pypdf"
        except Exception as exc:
            logger.debug("pypdf extraction unavailable or failed (%s).", exc)

        # 3. Fallback text decode (handles plain-text/synthetic PDF fixtures)
        raw = pdf_path.read_bytes()
        text = raw.decode("utf-8", errors="ignore").strip()
        return text, "text_fallback"

    def _call_grobid(self, pdf_path: Path) -> dict[str, Any] | None:
        if httpx is None:
            return None
        url = f"{self.settings.grobid_url.rstrip('/')}/api/processFulltextDocument"
        try:
            with pdf_path.open("rb") as fh:
                files = {"input": (pdf_path.name, fh, "application/pdf")}
                with httpx.Client(timeout=15.0) as client:
                    resp = client.post(url, files=files)
                    resp.raise_for_status()
                    return parse_grobid_tei(resp.text)
        except Exception as exc:
            logger.debug(
                "GROBID unavailable at %s (%s); continuing without TEI enrichment.",
                url,
                exc,
            )
            return None

    def ingest_pdf(
        self,
        pdf_path: Path,
        domain: str = "general",
        mission_id: str | None = None,
    ) -> dict[str, Any]:
        """Extract, chunk, and index a local PDF into Qdrant, Neo4j, and SQL."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        markdown_text, extractor = self._extract_pdf_markdown(path)
        tei = self._call_grobid(path)
        grobid_used = tei is not None

        if tei and not markdown_text.strip() and tei.get("sections"):
            markdown_text = "\n\n".join(f"## {head}\n\n{body}" for head, body in tei["sections"])

        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        if tei and tei.get("doi"):
            paper_id = f"doi:{tei['doi']}"
        elif tei and tei.get("arxiv_id"):
            paper_id = f"arxiv:{tei['arxiv_id']}"
        else:
            paper_id = f"local:{file_hash}"

        title = (tei.get("title") if tei else "") or path.stem.replace("_", " ")
        authors = list(tei.get("authors", [])) if tei else []
        year = tei.get("year") if tei else None
        venue = tei.get("venue") if tei else None
        abstract = (tei.get("abstract") if tei else "") or markdown_text[:600]
        citations = list(tei.get("citations", [])) if tei else []

        chunks = chunk_markdown(markdown_text)
        if not chunks and abstract:
            chunks = [("Abstract", abstract)]

        passages = [
            Passage(
                id=f"{paper_id}#chunk:{idx}",
                text=chunk_text,
                paper_id=paper_id,
                mission_id=mission_id,
                section=section,
                domain=domain,
                metadata={
                    "title": title,
                    "chunk_index": idx,
                    "source": "local_pdf",
                    "pdf_path": str(path),
                },
            )
            for idx, (section, chunk_text) in enumerate(chunks)
        ]

        chunks_indexed = self.qdrant.upsert_passages(passages)
        concepts, methods = _extract_concepts_and_methods(
            markdown_text, title=title, sections=[s for s, _ in chunks]
        )
        self.neo4j.upsert_paper_graph(
            paper_id=paper_id,
            title=title,
            year=year,
            concepts=concepts,
            methods=methods,
            citations=citations,
        )
        self.repo.upsert_paper(
            {
                "id": paper_id,
                "title": title,
                "authors_json": authors,
                "year": year,
                "venue": venue,
                "abstract": abstract,
                "source": "local_pdf",
                "pdf_path": str(path),
                "citations_json": citations,
            }
        )

        return {
            "paper_id": paper_id,
            "title": title,
            "chunks_indexed": chunks_indexed,
            "citations_found": len(citations),
            "grobid_used": grobid_used,
            "extractor": extractor,
        }

    def ingest_zotero_bibtex(self, bib_path: Path, domain: str = "general") -> int:
        """Parse a Zotero BibTeX export and index papers + linked local PDFs."""
        path = Path(bib_path)
        if not path.exists():
            raise FileNotFoundError(f"BibTeX file not found: {path}")

        bib_text = path.read_text(encoding="utf-8", errors="ignore")
        entries = parse_bibtex_entries(bib_text)
        ingested = 0

        for entry in entries:
            paper_id = entry["id"]
            title = entry["title"]
            abstract = entry["abstract"]
            resolved_pdf: Path | None = None
            if entry.get("pdf_path"):
                cand = Path(entry["pdf_path"])
                if not cand.is_absolute():
                    cand = (path.parent / cand).resolve()
                if cand.exists():
                    resolved_pdf = cand

            self.repo.upsert_paper(
                {
                    "id": paper_id,
                    "title": title,
                    "authors_json": entry["authors"],
                    "year": entry["year"],
                    "venue": entry["venue"],
                    "abstract": abstract,
                    "source": "zotero",
                    "pdf_path": str(resolved_pdf) if resolved_pdf else entry.get("pdf_path"),
                    "citations_json": entry["citations"],
                }
            )

            summary_text = f"{title}\n\n{abstract}".strip()
            if summary_text:
                self.qdrant.upsert_passages(
                    [
                        Passage(
                            id=f"{paper_id}#abstract",
                            text=summary_text,
                            paper_id=paper_id,
                            section="Abstract",
                            domain=domain,
                            metadata={"title": title, "source": "zotero"},
                        )
                    ]
                )
            concepts, methods = _extract_concepts_and_methods(summary_text, title=title)
            self.neo4j.upsert_paper_graph(
                paper_id=paper_id,
                title=title,
                year=entry["year"],
                concepts=concepts,
                methods=methods,
                citations=entry["citations"],
            )

            if resolved_pdf is not None:
                try:
                    self.ingest_pdf(resolved_pdf, domain=domain)
                except Exception as exc:
                    logger.warning("Failed to ingest linked Zotero PDF %s: %s", resolved_pdf, exc)

            ingested += 1

        return ingested

    def sync_zotero_sqlite(self, zotero_dir: Path | None = None, domain: str = "general") -> int:
        """Safely copy and read `zotero.sqlite` read-only to index papers & PDFs."""
        base_dir = Path(zotero_dir) if zotero_dir is not None else self.settings.zotero_dir
        if base_dir is None:
            return 0
        sqlite_src = base_dir / "zotero.sqlite"
        if not sqlite_src.exists():
            logger.warning("Zotero SQLite database not found at %s", sqlite_src)
            return 0

        synced = 0
        with tempfile.TemporaryDirectory(prefix="thor_zotero_") as tmpdir:
            tmp_db = Path(tmpdir) / "zotero.sqlite"
            shutil.copy2(sqlite_src, tmp_db)

            conn = sqlite3.connect(f"file:{tmp_db}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(
                    """
                    SELECT i.itemID, i.key
                    FROM items i
                    LEFT JOIN deletedItems d ON d.itemID = i.itemID
                    WHERE d.itemID IS NULL
                    """
                ).fetchall()

                field_rows = conn.execute(
                    """
                    SELECT id.itemID, f.fieldName, idv.value
                    FROM itemData id
                    JOIN fields f ON f.fieldID = id.fieldID
                    JOIN itemDataValues idv ON idv.valueID = id.valueID
                    """
                ).fetchall()
                item_fields: dict[int, dict[str, str]] = {}
                for fr in field_rows:
                    item_fields.setdefault(int(fr["itemID"]), {})[str(fr["fieldName"])] = str(
                        fr["value"]
                    )

                creator_rows = conn.execute(
                    """
                    SELECT ic.itemID, c.firstName, c.lastName
                    FROM itemCreators ic
                    JOIN creators c ON c.creatorID = ic.creatorID
                    ORDER BY ic.orderIndex ASC
                    """
                ).fetchall()
                item_authors: dict[int, list[str]] = {}
                for cr in creator_rows:
                    name = _collapse_ws(f"{cr['firstName'] or ''} {cr['lastName'] or ''}")
                    if name:
                        item_authors.setdefault(int(cr["itemID"]), []).append(name)

                attachment_map: dict[int, Path] = {}
                try:
                    att_rows = conn.execute(
                        """
                        SELECT ia.parentItemID, i.key AS attKey, ia.path
                        FROM itemAttachments ia
                        JOIN items i ON i.itemID = ia.itemID
                        WHERE ia.parentItemID IS NOT NULL
                          AND ia.contentType = 'application/pdf'
                        """
                    ).fetchall()
                    for ar in att_rows:
                        raw_path = str(ar["path"] or "")
                        if raw_path.startswith("storage:"):
                            fname = raw_path.removeprefix("storage:")
                            cand = base_dir / "storage" / str(ar["attKey"]) / fname
                            if cand.exists():
                                attachment_map[int(ar["parentItemID"])] = cand
                        elif raw_path:
                            cand = Path(raw_path)
                            if cand.exists():
                                attachment_map[int(ar["parentItemID"])] = cand
                except sqlite3.Error:
                    pass

                for row in rows:
                    item_id = int(row["itemID"])
                    fields = item_fields.get(item_id)
                    if not fields or "title" not in fields:
                        continue
                    title = fields["title"].strip()
                    if not title:
                        continue
                    doi = fields.get("DOI") or fields.get("doi")
                    paper_id = f"doi:{doi.strip()}" if doi else f"zotero:{row['key']}"
                    year_match = _YEAR_RE.search(fields.get("date", ""))
                    year = int(year_match.group(1)) if year_match else None
                    venue = fields.get("publicationTitle") or fields.get("proceedingsTitle") or None
                    abstract = fields.get("abstractNote", "")
                    pdf_file = attachment_map.get(item_id)

                    self.repo.upsert_paper(
                        {
                            "id": paper_id,
                            "title": title,
                            "authors_json": item_authors.get(item_id, []),
                            "year": year,
                            "venue": venue,
                            "abstract": abstract,
                            "source": "zotero",
                            "pdf_path": str(pdf_file) if pdf_file else None,
                            "citations_json": [],
                        }
                    )

                    passage_text = f"{title}\n\n{abstract}".strip()
                    if passage_text:
                        self.qdrant.upsert_passages(
                            [
                                Passage(
                                    id=f"{paper_id}#abstract",
                                    text=passage_text,
                                    paper_id=paper_id,
                                    section="Abstract",
                                    domain=domain,
                                    metadata={"title": title, "source": "zotero_sqlite"},
                                )
                            ]
                        )

                    concepts, methods = _extract_concepts_and_methods(passage_text, title=title)
                    self.neo4j.upsert_paper_graph(
                        paper_id=paper_id,
                        title=title,
                        year=year,
                        concepts=concepts,
                        methods=methods,
                        citations=[],
                    )

                    if pdf_file is not None:
                        try:
                            self.ingest_pdf(pdf_file, domain=domain)
                        except Exception as exc:
                            logger.warning("Failed to ingest Zotero PDF %s: %s", pdf_file, exc)
                    synced += 1
            finally:
                conn.close()

        return synced

    def ingest_research_note(
        self,
        mission_id: str,
        title: str,
        markdown_text: str,
        domain: str = "general",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Index lab findings and failed-experiment lessons into Qdrant + Neo4j."""
        chunks = chunk_markdown(markdown_text)
        if not chunks:
            return 0

        note_hash = hashlib.sha256(f"{mission_id}:{title}:{markdown_text}".encode()).hexdigest()[
            :12
        ]
        base_meta = {"title": title, "source": "research_note", **(metadata or {})}

        passages = [
            Passage(
                id=f"note:{mission_id}:{note_hash}#chunk:{idx}",
                text=chunk_text,
                paper_id=None,
                mission_id=mission_id,
                section=section,
                domain=domain,
                metadata={**base_meta, "chunk_index": idx},
            )
            for idx, (section, chunk_text) in enumerate(chunks)
        ]
        count = self.qdrant.upsert_passages(passages)

        concepts, methods = _extract_concepts_and_methods(
            markdown_text, title=title, sections=[s for s, _ in chunks]
        )
        self.neo4j.upsert_paper_graph(
            paper_id=f"note:{mission_id}:{note_hash}",
            title=title,
            year=None,
            concepts=concepts,
            methods=methods,
            citations=[],
        )
        return count


__all__ = [
    "DocumentIngestionPipeline",
    "chunk_markdown",
    "parse_bibtex_entries",
    "parse_grobid_tei",
]
