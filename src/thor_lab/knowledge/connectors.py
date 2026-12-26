"""Async rate-limited, disk-cached academic literature connectors.

Supports arXiv (Atom XML), Semantic Scholar (Graph API v1), OpenAlex (including
inverted-index abstract reconstruction), and Crossref, with cross-source
deduplication and citation graph expansion.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from defusedxml import ElementTree as ET
from pydantic import BaseModel, Field

from thor_lab.config import Settings, get_settings

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"
_ARXIV_VERSION_RE = re.compile(r"v\d+$")
_ARXIV_ID_EXTRACT_RE = re.compile(
    r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z-]+(?:\.[A-Z]{2})?/[0-9]{7})"
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class LiteraturePaper(BaseModel):
    """Canonical representation of a paper returned by literature connectors."""

    canonical_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    abstract: str = ""
    url: str = ""
    pdf_url: str | None = None
    source: str
    citations: list[str] = Field(default_factory=list)


def normalize_title(title: str) -> str:
    """Normalize a paper title for cross-source deduplication."""
    return _NON_ALNUM_RE.sub(" ", (title or "").lower()).strip()


def normalize_arxiv_id(raw: str) -> str:
    """Extract canonical arXiv identifier without trailing version suffix."""
    val = (raw or "").strip()
    m = _ARXIV_ID_EXTRACT_RE.search(val)
    if m:
        val = m.group(1)
    val = val.removeprefix("arxiv:").removeprefix("arXiv:").strip()
    val = _ARXIV_VERSION_RE.sub("", val)
    return f"arxiv:{val}"


def normalize_doi(raw: str) -> str:
    """Normalize a DOI into canonical `doi:<lower>` form."""
    val = (raw or "").strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:", "DOI:"):
        if val.startswith(prefix):
            val = val[len(prefix) :]
    return f"doi:{val.strip().lower()}"


def reconstruct_openalex_abstract(
    inverted_index: dict[str, list[int]] | None,
) -> str:
    """Reconstruct plain-text abstract from an OpenAlex `abstract_inverted_index`."""
    if not inverted_index:
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            try:
                positioned.append((int(pos), str(word)))
            except (TypeError, ValueError):
                continue
    if not positioned:
        return ""
    positioned.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positioned).strip()


def parse_arxiv_atom(xml_text: str) -> list[LiteraturePaper]:
    """Parse an arXiv Atom XML feed into `LiteraturePaper` objects."""
    if not xml_text or not xml_text.strip():
        return []
    root = ET.fromstring(xml_text)
    papers: list[LiteraturePaper] = []

    for entry in root.findall(f"{_ATOM_NS}entry"):
        raw_id = (entry.findtext(f"{_ATOM_NS}id") or "").strip()
        title = re.sub(r"\s+", " ", entry.findtext(f"{_ATOM_NS}title") or "").strip()
        if not raw_id and not title:
            continue

        canonical_id = normalize_arxiv_id(raw_id)
        authors = [
            re.sub(r"\s+", " ", a.findtext(f"{_ATOM_NS}name") or "").strip()
            for a in entry.findall(f"{_ATOM_NS}author")
        ]
        authors = [a for a in authors if a]

        published = (entry.findtext(f"{_ATOM_NS}published") or "").strip()
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None

        summary = re.sub(r"\s+", " ", entry.findtext(f"{_ATOM_NS}summary") or "").strip()

        journal_ref = (entry.findtext(f"{_ARXIV_NS}journal_ref") or "").strip()
        prim_cat_el = entry.find(f"{_ARXIV_NS}primary_category")
        prim_cat = prim_cat_el.attrib.get("term", "").strip() if prim_cat_el is not None else ""
        venue = journal_ref or (f"arXiv:{prim_cat}" if prim_cat else "arXiv")

        pdf_url: str | None = None
        abs_url = raw_id
        for link in entry.findall(f"{_ATOM_NS}link"):
            href = link.attrib.get("href", "").strip()
            rel = link.attrib.get("rel", "")
            ltype = link.attrib.get("type", "")
            ltitle = link.attrib.get("title", "")
            if ltitle == "pdf" or ltype == "application/pdf":
                pdf_url = href
            elif rel == "alternate" and href:
                abs_url = href
        if not pdf_url and canonical_id.startswith("arxiv:"):
            aid = canonical_id.removeprefix("arxiv:")
            pdf_url = f"https://arxiv.org/pdf/{aid}.pdf"

        papers.append(
            LiteraturePaper(
                canonical_id=canonical_id,
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                abstract=summary,
                url=abs_url,
                pdf_url=pdf_url,
                source="arxiv",
                citations=[],
            )
        )
    return papers


def parse_semantic_scholar_response(data: dict[str, Any]) -> list[LiteraturePaper]:
    """Parse Semantic Scholar Graph API v1 search/citation payload."""
    items = data.get("data")
    if not isinstance(items, list):
        return []
    papers: list[LiteraturePaper] = []

    for raw_item in items:
        item = raw_item.get("citedPaper") or raw_item.get("citingPaper") or raw_item
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or "").strip()
        if not title:
            continue
        ext_ids = item.get("externalIds") or {}
        if ext_ids.get("DOI"):
            cid = normalize_doi(str(ext_ids["DOI"]))
        elif ext_ids.get("ArXiv"):
            cid = normalize_arxiv_id(str(ext_ids["ArXiv"]))
        else:
            cid = f"s2:{item.get('paperId') or hashlib.sha256(title.encode()).hexdigest()[:12]}"

        authors = [
            str(a.get("name", "")).strip()
            for a in (item.get("authors") or [])
            if isinstance(a, dict) and a.get("name")
        ]
        open_pdf = item.get("openAccessPdf") or {}
        pdf_url = open_pdf.get("url") if isinstance(open_pdf, dict) else None
        year_val = item.get("year")
        year = int(year_val) if isinstance(year_val, int) else None

        papers.append(
            LiteraturePaper(
                canonical_id=cid,
                title=title,
                authors=authors,
                year=year,
                venue=(item.get("venue") or None),
                abstract=str(item.get("abstract") or "").strip(),
                url=str(item.get("url") or ""),
                pdf_url=pdf_url,
                source="semantic_scholar",
                citations=[],
            )
        )
    return papers


def parse_openalex_response(data: dict[str, Any]) -> list[LiteraturePaper]:
    """Parse OpenAlex works payload, reconstructing inverted-index abstracts."""
    items = data.get("results")
    if not isinstance(items, list):
        return []
    papers: list[LiteraturePaper] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or item.get("display_name") or "").strip()
        if not title:
            continue
        ids = item.get("ids") or {}
        doi = item.get("doi") or ids.get("doi")
        if doi:
            cid = normalize_doi(str(doi))
        else:
            oa_id = str(item.get("id") or "").rstrip("/").split("/")[-1]
            title_hash = hashlib.sha256(title.encode()).hexdigest()[:12]
            cid = f"openalex:{oa_id}" if oa_id else f"openalex:{title_hash}"

        authors: list[str] = []
        for authorship in item.get("authorships") or []:
            author_obj = (authorship or {}).get("author") or {}
            name = (author_obj.get("display_name") or "").strip()
            if name:
                authors.append(name)

        year_val = item.get("publication_year")
        year = int(year_val) if isinstance(year_val, int) else None

        primary_loc = item.get("primary_location") or {}
        source_obj = (primary_loc.get("source") or {}) if isinstance(primary_loc, dict) else {}
        venue = source_obj.get("display_name") or None
        pdf_url = primary_loc.get("pdf_url") if isinstance(primary_loc, dict) else None
        if not pdf_url:
            oa_info = item.get("open_access") or {}
            if isinstance(oa_info, dict):
                pdf_url = oa_info.get("oa_url")

        abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        referenced = [
            f"openalex:{str(ref).rstrip('/').split('/')[-1]}"
            for ref in (item.get("referenced_works") or [])
            if ref
        ]

        papers.append(
            LiteraturePaper(
                canonical_id=cid,
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                abstract=abstract,
                url=str(item.get("id") or ""),
                pdf_url=pdf_url,
                source="openalex",
                citations=referenced[:25],
            )
        )
    return papers


def parse_crossref_response(data: dict[str, Any]) -> list[LiteraturePaper]:
    """Parse Crossref `/works` response."""
    message = data.get("message") or {}
    items = message.get("items")
    if not isinstance(items, list):
        return []
    papers: list[LiteraturePaper] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        titles = item.get("title") or []
        title = str(titles[0]).strip() if titles else ""
        if not title:
            continue
        doi = item.get("DOI")
        title_hash = hashlib.sha256(title.encode()).hexdigest()[:12]
        cid = normalize_doi(str(doi)) if doi else f"crossref:{title_hash}"

        authors: list[str] = []
        for a in item.get("author") or []:
            if not isinstance(a, dict):
                continue
            full = f"{a.get('given', '')} {a.get('family', '')}".strip()
            if full:
                authors.append(full)

        year: int | None = None
        for key in ("published-print", "published-online", "issued", "created"):
            date_parts = (item.get(key) or {}).get("date-parts") or []
            if date_parts and date_parts[0] and isinstance(date_parts[0][0], int):
                year = int(date_parts[0][0])
                break

        containers = item.get("container-title") or []
        venue = str(containers[0]).strip() if containers else None
        raw_abs = str(item.get("abstract") or "")
        abstract = re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", raw_abs)).strip()

        pdf_url: str | None = None
        for link in item.get("link") or []:
            if isinstance(link, dict) and link.get("content-type") == "application/pdf":
                pdf_url = link.get("URL")
                break

        papers.append(
            LiteraturePaper(
                canonical_id=cid,
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                abstract=abstract,
                url=str(item.get("URL") or (f"https://doi.org/{doi}" if doi else "")),
                pdf_url=pdf_url,
                source="crossref",
                citations=[],
            )
        )
    return papers


def deduplicate_papers(papers: list[LiteraturePaper]) -> list[LiteraturePaper]:
    """Deduplicate papers by canonical DOI/arXiv ID and normalized title."""
    by_key: dict[str, LiteraturePaper] = {}
    title_to_key: dict[str, str] = {}
    ordered_keys: list[str] = []

    def _merge(existing: LiteraturePaper, incoming: LiteraturePaper) -> LiteraturePaper:
        # Prefer doi:/arxiv: canonical IDs over source-specific IDs
        cid = existing.canonical_id
        if not cid.startswith(("doi:", "arxiv:")) and incoming.canonical_id.startswith(
            ("doi:", "arxiv:")
        ):
            cid = incoming.canonical_id
        return LiteraturePaper(
            canonical_id=cid,
            title=existing.title if len(existing.title) >= len(incoming.title) else incoming.title,
            authors=existing.authors or incoming.authors,
            year=existing.year if existing.year is not None else incoming.year,
            venue=existing.venue or incoming.venue,
            abstract=(
                existing.abstract
                if len(existing.abstract) >= len(incoming.abstract)
                else incoming.abstract
            ),
            url=existing.url or incoming.url,
            pdf_url=existing.pdf_url or incoming.pdf_url,
            source=existing.source,
            citations=list(dict.fromkeys([*existing.citations, *incoming.citations])),
        )

    for paper in papers:
        norm_t = normalize_title(paper.title)
        id_key = paper.canonical_id.lower()
        match_key: str | None = None

        if id_key in by_key:
            match_key = id_key
        elif norm_t and norm_t in title_to_key:
            match_key = title_to_key[norm_t]

        if match_key is not None:
            merged = _merge(by_key[match_key], paper)
            by_key[match_key] = merged
            if norm_t:
                title_to_key[norm_t] = match_key
        else:
            by_key[id_key] = paper
            ordered_keys.append(id_key)
            if norm_t:
                title_to_key[norm_t] = id_key

    return [by_key[k] for k in ordered_keys]


class LiteratureConnectors:
    """Rate-limited, disk-cached async academic literature fetcher."""

    def __init__(
        self,
        settings: Settings | None = None,
        cache_dir: Path | None = None,
        max_concurrency: int = 4,
        min_interval_sec: float = 0.35,
        cache_ttl_sec: int = 7 * 86400,
        http_client: Any = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.cache_dir = Path(
            cache_dir if cache_dir is not None else self.settings.thor_data_dir / "literature_cache"
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_sec = min_interval_sec
        self.cache_ttl_sec = cache_ttl_sec
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._host_locks: dict[str, asyncio.Lock] = {}
        self._host_last_ts: dict[str, float] = {}
        self._http_client = http_client

    def _cache_path(self, cache_key: str) -> Path:
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, cache_key: str) -> Any | None:
        path = self._cache_path(cache_key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            ts = float(payload.get("ts", 0.0))
            if time.time() - ts <= self.cache_ttl_sec:
                return payload.get("data")
        except Exception:
            return None
        return None

    def _write_cache(self, cache_key: str, data: Any) -> None:
        path = self._cache_path(cache_key)
        try:
            path.write_text(
                json.dumps({"ts": time.time(), "data": data}, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.debug("Failed to write literature cache %s: %s", path, exc)

    async def _fetch(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        expect_json: bool = True,
        headers: dict[str, str] | None = None,
    ) -> Any | None:
        cache_key = json.dumps(
            {"url": url, "params": params or {}, "json": expect_json},
            sort_keys=True,
        )
        cached = self._read_cache(cache_key)
        if cached is not None:
            return cached

        if not self.settings.allow_internet_literature:
            logger.info(
                "Internet literature fetching disabled (`allow_internet_literature=False`); "
                "cache miss for %s.",
                url,
            )
            return None

        if httpx is None and self._http_client is None:
            logger.warning("httpx not installed; cannot fetch %s", url)
            return None

        host = urlparse(url).netloc
        lock = self._host_locks.setdefault(host, asyncio.Lock())
        req_headers = {
            "User-Agent": "thor-research-lab/0.1 (mailto:thor-lab@localhost)",
            **(headers or {}),
        }

        async with self._semaphore:
            async with lock:
                now = time.monotonic()
                elapsed = now - self._host_last_ts.get(host, 0.0)
                if elapsed < self.min_interval_sec:
                    await asyncio.sleep(self.min_interval_sec - elapsed)
                self._host_last_ts[host] = time.monotonic()

            try:
                if self._http_client is not None:
                    resp = await self._http_client.get(url, params=params, headers=req_headers)
                    resp.raise_for_status()
                    data = resp.json() if expect_json else resp.text
                else:
                    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                        resp = await client.get(url, params=params, headers=req_headers)
                        resp.raise_for_status()
                        data = resp.json() if expect_json else resp.text
                self._write_cache(cache_key, data)
                return data
            except Exception as exc:
                logger.warning("Literature request failed for %s: %s", url, exc)
                return None

    async def search_arxiv(self, query: str, max_results: int = 10) -> list[LiteraturePaper]:
        """Search arXiv via the Atom API."""
        xml_text = await self._fetch(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
            },
            expect_json=False,
        )
        if not isinstance(xml_text, str):
            return []
        return parse_arxiv_atom(xml_text)[:max_results]

    async def search_semantic_scholar(
        self, query: str, max_results: int = 10
    ) -> list[LiteraturePaper]:
        """Search Semantic Scholar Graph API v1."""
        data = await self._fetch(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={
                "query": query,
                "limit": max_results,
                "fields": "paperId,externalIds,title,authors,year,venue,abstract,url,openAccessPdf",
            },
            expect_json=True,
        )
        if not isinstance(data, dict):
            return []
        return parse_semantic_scholar_response(data)[:max_results]

    async def search_openalex(self, query: str, max_results: int = 10) -> list[LiteraturePaper]:
        """Search OpenAlex works API and reconstruct inverted-index abstracts."""
        data = await self._fetch(
            "https://api.openalex.org/works",
            params={"search": query, "per-page": max_results},
            expect_json=True,
        )
        if not isinstance(data, dict):
            return []
        return parse_openalex_response(data)[:max_results]

    async def search_crossref(self, query: str, max_results: int = 10) -> list[LiteraturePaper]:
        """Search Crossref `/works` API."""
        data = await self._fetch(
            "https://api.crossref.org/works",
            params={"query": query, "rows": max_results},
            expect_json=True,
        )
        if not isinstance(data, dict):
            return []
        return parse_crossref_response(data)[:max_results]

    async def search_all(self, query: str, max_per_source: int = 5) -> list[LiteraturePaper]:
        """Search all academic sources concurrently and deduplicate results."""
        if not query.strip():
            return []
        results = await asyncio.gather(
            self.search_arxiv(query, max_results=max_per_source),
            self.search_semantic_scholar(query, max_results=max_per_source),
            self.search_openalex(query, max_results=max_per_source),
            self.search_crossref(query, max_results=max_per_source),
            return_exceptions=True,
        )
        combined: list[LiteraturePaper] = []
        for res in results:
            if isinstance(res, list):
                combined.extend(res)
            elif isinstance(res, Exception):
                logger.warning("Connector error during search_all: %s", res)
        return deduplicate_papers(combined)

    @staticmethod
    def _to_s2_paper_id(paper_id: str) -> str:
        pid = paper_id.strip()
        if pid.startswith("arxiv:"):
            return f"ARXIV:{pid.removeprefix('arxiv:')}"
        if pid.startswith("doi:"):
            return f"DOI:{pid.removeprefix('doi:')}"
        if pid.startswith("s2:"):
            return pid.removeprefix("s2:")
        return pid

    async def expand_citations(
        self, paper_id: str, depth: int = 1, limit: int = 15
    ) -> list[LiteraturePaper]:
        """Expand citations/references up to `depth` hops via Semantic Scholar / OpenAlex."""
        if not paper_id.strip() or limit <= 0 or depth <= 0:
            return []

        visited: set[str] = {paper_id.lower()}
        frontier: list[str] = [paper_id]
        collected: list[LiteraturePaper] = []
        fields = "paperId,externalIds,title,authors,year,venue,abstract,url,openAccessPdf"

        for _hop in range(min(depth, 2)):
            if not frontier or len(collected) >= limit:
                break
            next_frontier: list[str] = []
            for seed_id in frontier:
                if len(collected) >= limit:
                    break
                s2_id = quote(self._to_s2_paper_id(seed_id), safe=":")
                hop_papers: list[LiteraturePaper] = []

                for endpoint in ("references", "citations"):
                    data = await self._fetch(
                        f"https://api.semanticscholar.org/graph/v1/paper/{s2_id}/{endpoint}",
                        params={"fields": fields, "limit": limit},
                        expect_json=True,
                    )
                    if isinstance(data, dict):
                        hop_papers.extend(parse_semantic_scholar_response(data))

                # OpenAlex fallback if Semantic Scholar returned nothing
                if not hop_papers and seed_id.startswith(("doi:", "openalex:")):
                    oa_filter = (
                        f"cites:https://doi.org/{seed_id.removeprefix('doi:')}"
                        if seed_id.startswith("doi:")
                        else f"cites:{seed_id.removeprefix('openalex:')}"
                    )
                    oa_data = await self._fetch(
                        "https://api.openalex.org/works",
                        params={"filter": oa_filter, "per-page": limit},
                        expect_json=True,
                    )
                    if isinstance(oa_data, dict):
                        hop_papers.extend(parse_openalex_response(oa_data))

                for paper in hop_papers:
                    key = paper.canonical_id.lower()
                    if key not in visited:
                        visited.add(key)
                        collected.append(paper)
                        next_frontier.append(paper.canonical_id)
                        if len(collected) >= limit:
                            break
            frontier = next_frontier

        return deduplicate_papers(collected)[:limit]


__all__ = [
    "LiteratureConnectors",
    "LiteraturePaper",
    "deduplicate_papers",
    "normalize_arxiv_id",
    "normalize_doi",
    "normalize_title",
    "parse_arxiv_atom",
    "parse_crossref_response",
    "parse_openalex_response",
    "parse_semantic_scholar_response",
    "reconstruct_openalex_abstract",
]
