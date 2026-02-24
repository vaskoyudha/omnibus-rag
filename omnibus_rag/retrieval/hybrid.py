"""
Hybrid Retriever combining dense vector search with BM25 sparse retrieval.

Uses Reciprocal Rank Fusion (RRF) to merge results:
    score = sum(1 / (k + rank)) where k=60 (standard constant)

Supports:
- Dense vector search via Qdrant
- BM25 sparse search with Indonesian tokenization
- Query expansion with Indonesian legal synonyms
- Legal reference auto-detection for targeted retrieval
- CrossEncoder re-ranking (optional)
- Knowledge graph-aware score boosting (optional)
- Document authority hierarchy boosting
"""

import os
import re
import time
import logging
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from .base import SearchResult
from .tokenizer import tokenize_indonesian
from .embedders import (
    NVIDIAEmbedder,
    JinaEmbedder,
    NVIDIA_EMBEDDING_MODEL,
    NVIDIA_EMBEDDING_DIM,
    JINA_EMBEDDING_MODEL,
    JINA_EMBEDDING_DIM,
)

logger = logging.getLogger(__name__)

# Constants
COLLECTION_NAME = "indonesian_legal_docs"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
RRF_K = 60  # Standard RRF constant
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

USE_NVIDIA_EMBEDDINGS = os.getenv("USE_NVIDIA_EMBEDDINGS", "false").lower() == "true"
USE_JINA_EMBEDDINGS = os.getenv("USE_JINA_EMBEDDINGS", "true").lower() == "true"


class HybridRetriever:
    """
    Hybrid retriever combining dense vector search with BM25 sparse retrieval.

    Usage:
        retriever = HybridRetriever()
        results = retriever.hybrid_search("Apa itu Undang-Undang Cipta Kerja?", top_k=5)
    """

    # National law intent keywords — used by _is_national_law_query() to detect
    # queries about national legislation so Perda chunks can be deprioritized.
    _NATIONAL_LAW_KEYWORDS: list[str] = [
        "mendirikan pt", "pendirian pt", "syarat pt", "badan hukum",
        "perseroan terbatas", "modal dasar", "akta pendirian",
        "phk", "pesangon", "upah minimum", "hubungan kerja",
        "perjanjian kerja",
        "undang-undang", "peraturan pemerintah",
        "hukum nasional",
    ]

    def __init__(
        self,
        qdrant_url: str = QDRANT_URL,
        qdrant_api_key: str | None = QDRANT_API_KEY,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
        use_reranker: bool = True,
        use_nvidia: bool = USE_NVIDIA_EMBEDDINGS,
        use_jina: bool = USE_JINA_EMBEDDINGS,
        knowledge_graph: Any | None = None,
    ):
        """
        Initialize the hybrid retriever.

        Embedding provider precedence: Jina > NVIDIA > HuggingFace.

        Args:
            qdrant_url: Qdrant server URL
            qdrant_api_key: API key for Qdrant Cloud (optional for local)
            collection_name: Name of the Qdrant collection
            embedding_model: HuggingFace model for embeddings (ignored if use_jina/use_nvidia=True)
            use_reranker: Whether to use CrossEncoder for re-ranking
            use_nvidia: Whether to use NVIDIA NIM API embeddings (1024-dim)
            use_jina: Whether to use Jina AI embeddings (jina-embeddings-v3)
            knowledge_graph: Optional LegalKnowledgeGraph instance for KG-aware boosting
        """
        self.collection_name = collection_name
        self.qdrant_url = qdrant_url
        self.use_reranker = use_reranker
        self.use_nvidia = use_nvidia
        self.use_jina = use_jina
        self.knowledge_graph = knowledge_graph

        # Initialize Qdrant client
        if qdrant_api_key:
            self.client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=10)
        else:
            self.client = QdrantClient(url=qdrant_url, timeout=10)

        # Initialize embeddings — precedence: Jina > NVIDIA > HuggingFace
        if use_jina:
            logger.info(f"Using Jina embeddings: {JINA_EMBEDDING_MODEL}")
            self.embedder = JinaEmbedder()
            self.embedding_dim = JINA_EMBEDDING_DIM
        elif use_nvidia:
            logger.info(f"Using NVIDIA embeddings: {NVIDIA_EMBEDDING_MODEL}")
            self.embedder = NVIDIAEmbedder()
            self.embedding_dim = NVIDIA_EMBEDDING_DIM
        else:
            logger.info(f"Using HuggingFace embeddings: {embedding_model}")
            self.embedder = HuggingFaceEmbeddings(model_name=embedding_model)
            self.embedding_dim = EMBEDDING_DIM

        # Initialize CrossEncoder for re-ranking (optional)
        self.reranker = None
        _skip_reranker = os.environ.get("USE_DUMMY_RERANKER", "0") == "1"
        if use_reranker and not _skip_reranker:
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"Loading CrossEncoder reranker: {RERANKER_MODEL}")
                self.reranker = CrossEncoder(RERANKER_MODEL)
                logger.info("CrossEncoder reranker loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load CrossEncoder, continuing without re-ranking: {e}")
                self.reranker = None
        elif _skip_reranker:
            logger.info("CrossEncoder reranker skipped (USE_DUMMY_RERANKER=1)")

        # Load corpus for BM25
        self._corpus: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._load_corpus()

    def _load_corpus(self) -> None:
        """Load all documents from Qdrant for BM25 indexing."""
        collection_info = self.client.get_collection(self.collection_name)
        total_points = collection_info.points_count
        if total_points is None or total_points == 0:
            self._corpus = []
            self._bm25 = None
            return

        records, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=total_points,
            with_payload=True,
            with_vectors=False,
        )

        self._corpus = []
        tokenized_corpus = []

        for record in records:
            payload = record.payload
            if payload is None:
                continue
            text = payload.get("text", "")
            doc = {
                "id": record.id,
                "text": text,
                "citation": payload.get("citation", ""),
                "citation_id": payload.get("citation_id", ""),
                "metadata": {
                    k: v for k, v in payload.items()
                    if k not in ("text", "citation", "citation_id")
                },
            }
            self._corpus.append(doc)
            tokenized_corpus.append(tokenize_indonesian(str(text)))

        if tokenized_corpus:
            self._bm25 = BM25Okapi(tokenized_corpus)

    # ── Indonesian legal synonym groups for query expansion ──────────────
    _SYNONYM_GROUPS: list[list[str]] = [
        ["PT", "Perseroan Terbatas", "perusahaan"],
        ["CV", "Commanditaire Vennootschap", "persekutuan komanditer"],
        ["firma", "Fa", "persekutuan firma"],
        ["koperasi", "badan usaha koperasi"],
        ["BUMN", "Badan Usaha Milik Negara", "perusahaan negara"],
        ["BUMD", "Badan Usaha Milik Daerah", "perusahaan daerah"],
        ["yayasan", "badan hukum yayasan", "organisasi nirlaba"],
        ["direksi", "direktur", "pengurus perseroan"],
        ["komisaris", "dewan komisaris", "pengawas"],
        ["RUPS", "Rapat Umum Pemegang Saham"],
        ["karyawan", "pekerja", "buruh", "tenaga kerja"],
        ["PHK", "Pemutusan Hubungan Kerja", "pemberhentian kerja"],
        ["PKWT", "Perjanjian Kerja Waktu Tertentu", "kontrak kerja"],
        ["PKWTT", "Perjanjian Kerja Waktu Tidak Tertentu", "karyawan tetap"],
        ["gaji", "upah", "penghasilan", "remunerasi"],
        ["UMR", "UMK", "UMP", "upah minimum", "upah minimum regional"],
        ["pesangon", "uang pesangon", "kompensasi PHK"],
        ["lembur", "kerja lembur", "waktu kerja tambahan"],
        ["cuti", "cuti tahunan", "istirahat kerja", "hak istirahat"],
        ["serikat pekerja", "serikat buruh", "organisasi pekerja"],
        ["NIB", "Nomor Induk Berusaha", "izin berusaha"],
        ["izin", "perizinan", "lisensi", "permit"],
        ["OSS", "Online Single Submission", "perizinan daring"],
        ["UMKM", "Usaha Mikro Kecil Menengah", "usaha kecil"],
        ["TDP", "Tanda Daftar Perusahaan"],
        ["SIUP", "Surat Izin Usaha Perdagangan", "izin usaha"],
        ["IMB", "Izin Mendirikan Bangunan", "PBG", "Persetujuan Bangunan Gedung"],
        ["pajak", "perpajakan", "fiskal"],
        ["NPWP", "Nomor Pokok Wajib Pajak"],
        ["PPN", "Pajak Pertambahan Nilai", "VAT"],
        ["PPh", "Pajak Penghasilan", "income tax"],
        ["Bea Cukai", "kepabeanan", "cukai"],
        ["retribusi", "pungutan daerah", "retribusi daerah"],
        ["modal", "investasi", "penanaman modal"],
        ["PMA", "Penanaman Modal Asing", "investasi asing"],
        ["PMDN", "Penanaman Modal Dalam Negeri", "investasi domestik"],
        ["tanah", "agraria", "pertanahan"],
        ["lingkungan", "lingkungan hidup", "ekologi"],
        ["Amdal", "Analisis Mengenai Dampak Lingkungan", "kajian lingkungan"],
        ["HGU", "Hak Guna Usaha", "hak atas tanah"],
        ["UU", "Undang-Undang", "undang undang"],
        ["PP", "Peraturan Pemerintah"],
        ["Perpres", "Peraturan Presiden"],
        ["Permen", "Peraturan Menteri"],
        ["Perda", "Peraturan Daerah"],
        ["Perpu", "Peraturan Pemerintah Pengganti Undang-Undang"],
        ["SKB", "Surat Keputusan Bersama"],
        ["KUHPerdata", "Kitab Undang-Undang Hukum Perdata", "BW", "Burgerlijk Wetboek"],
        ["KUHP", "Kitab Undang-Undang Hukum Pidana", "KUHPidana"],
        ["KUHAP", "Kitab Undang-Undang Hukum Acara Pidana"],
        ["pidana", "kriminal", "hukum pidana"],
        ["perdata", "sipil", "hukum perdata", "hukum privat"],
        ["kontrak", "perjanjian", "perikatan"],
        ["gugatan", "tuntutan", "dakwaan"],
        ["banding", "naik banding", "upaya hukum banding"],
        ["Cipta Kerja", "Omnibus Law", "UU 11/2020"],
        ["data pribadi", "privasi", "PDP", "pelindungan data"],
        ["CSR", "Tanggung Jawab Sosial", "tanggung jawab sosial dan lingkungan", "TJSL"],
        ["BPJS", "Badan Penyelenggara Jaminan Sosial", "jaminan sosial"],
        ["PKB", "Perjanjian Kerja Bersama", "kesepakatan kerja bersama"],
    ]

    def expand_query(self, query: str) -> list[str]:
        """
        Generate query variants using rule-based synonym expansion.

        Returns the original query plus up to 2 expanded variants.
        """
        queries = [query]
        query_lower = query.lower()

        expanded_terms = []
        for group in self._SYNONYM_GROUPS:
            for term in group:
                if term.lower() in query_lower:
                    alternatives = [t for t in group if t.lower() != term.lower()]
                    if alternatives:
                        expanded_terms.append((term, alternatives))
                    break

        if expanded_terms:
            variant1 = query
            for original_term, alternatives in expanded_terms[:2]:
                pattern = re.compile(re.escape(original_term), re.IGNORECASE)
                variant1 = pattern.sub(alternatives[0], variant1, count=1)
            if variant1 != query and variant1 not in queries:
                queries.append(variant1)

            extra_keywords = []
            for _, alternatives in expanded_terms:
                extra_keywords.extend(alternatives[:1])
            if extra_keywords:
                variant2 = query + " " + " ".join(extra_keywords[:3])
                if variant2 not in queries:
                    queries.append(variant2)

        return queries[:3]

    # ── Legal reference detection ────────────────────────────────────────
    _LEGAL_REF_PATTERNS: list[re.Pattern[str]] = [
        re.compile(
            r"[Pp]asal\s+(\d+)"
            r"\s+(?:ayat\s+\((\d+)\)\s+)?"
            r"(UU|PP|Perpres|Permen|Perda|Perpu)"
            r"\s+(?:(?:No(?:mor)?\.?\s*)?(\d+)"
            r"(?:\s+[Tt]ahun\s+|\s*/\s*)(\d{4}))",
            re.IGNORECASE,
        ),
        re.compile(
            r"(UU|PP|Perpres|Permen|Perda|Perpu)"
            r"\s+(?:No(?:mor)?\.?\s*)?(\d+)"
            r"(?:\s+[Tt]ahun\s+|\s*/\s*)(\d{4})",
            re.IGNORECASE,
        ),
        re.compile(
            r"[Pp]asal\s+(\d+)"
            r"\s+(?:ayat\s+\((\d+)\)\s+)?"
            r"(UU|PP|Perpres|Permen|Perda|Perpu)"
            r"\s+(\d+)/(\d{4})",
            re.IGNORECASE,
        ),
    ]

    _JENIS_CANONICAL: dict[str, str] = {
        "uu": "UU",
        "undang-undang": "UU",
        "pp": "PP",
        "peraturan pemerintah": "PP",
        "perpres": "Perpres",
        "peraturan presiden": "Perpres",
        "permen": "Permen",
        "peraturan menteri": "Permen",
        "perda": "Perda",
        "peraturan daerah": "Perda",
        "perpu": "Perpu",
    }

    def detect_legal_references(self, query: str) -> dict[str, Any] | None:
        """Detect structured Indonesian legal references in a query string."""
        for pattern in [self._LEGAL_REF_PATTERNS[0], self._LEGAL_REF_PATTERNS[2]]:
            m = pattern.search(query)
            if m:
                groups = m.groups()
                pasal = groups[0]
                ayat = groups[1]
                jenis_raw = groups[2]
                nomor = groups[3]
                tahun = groups[4]

                jenis = self._JENIS_CANONICAL.get(jenis_raw.lower(), jenis_raw)

                conditions: dict[str, Any] = {
                    "jenis_dokumen": jenis,
                    "nomor": str(nomor),
                    "tahun": int(tahun),
                    "pasal": str(pasal),
                }
                if ayat:
                    conditions["ayat"] = str(ayat)

                logger.info("Legal reference detected: %s → filter %s", m.group(), conditions)
                return conditions

        m = self._LEGAL_REF_PATTERNS[1].search(query)
        if m:
            jenis_raw, nomor, tahun = m.groups()
            jenis = self._JENIS_CANONICAL.get(jenis_raw.lower(), jenis_raw)
            conditions = {
                "jenis_dokumen": jenis,
                "nomor": str(nomor),
                "tahun": int(tahun),
            }
            logger.info("Legal reference detected: %s → filter %s", m.group(), conditions)
            return conditions

        return None

    def dense_search(
        self,
        query: str,
        top_k: int = 10,
        filter_conditions: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Perform dense vector search using Qdrant."""
        query_embedding = self.embedder.embed_query(query)

        search_filter = None
        if filter_conditions:
            conditions = []
            for key, value in filter_conditions.items():
                conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=value))
                )
            search_filter = Filter(must=conditions)

        from qdrant_client.models import QueryRequest

        query_response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k,
            query_filter=search_filter,
            with_payload=True,
        )

        search_results = []
        for hit in query_response.points:
            payload = hit.payload
            if payload is None:
                continue
            search_results.append(SearchResult(
                id=int(hit.id),
                text=payload.get("text", ""),
                citation=payload.get("citation", ""),
                citation_id=payload.get("citation_id", ""),
                score=hit.score,
                metadata={
                    k: v for k, v in payload.items()
                    if k not in ("text", "citation", "citation_id")
                },
            ))

        return search_results

    def sparse_search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Perform BM25 sparse search over the corpus."""
        if not self._bm25 or not self._corpus:
            return []

        query_tokens = tokenize_indonesian(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored_indices = [(i, score) for i, score in enumerate(scores)]
        scored_indices.sort(key=lambda x: x[1], reverse=True)
        top_indices = scored_indices[:top_k]

        results = []
        for idx, score in top_indices:
            if score > 0:
                doc = self._corpus[idx]
                results.append(SearchResult(
                    id=doc["id"],
                    text=doc["text"],
                    citation=doc["citation"],
                    citation_id=doc["citation_id"],
                    score=score,
                    metadata=doc["metadata"],
                ))

        return results

    def _rrf_fusion(
        self,
        dense_results: list[SearchResult],
        sparse_results: list[SearchResult],
        k: int = RRF_K,
    ) -> list[tuple[SearchResult, float]]:
        """Apply Reciprocal Rank Fusion to combine results."""
        rrf_scores: dict[int, float] = {}
        result_map: dict[int, SearchResult] = {}

        for rank, result in enumerate(dense_results, start=1):
            doc_id = result.id
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank)
            if doc_id not in result_map:
                result_map[doc_id] = result

        for rank, result in enumerate(sparse_results, start=1):
            doc_id = result.id
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank)
            if doc_id not in result_map:
                result_map[doc_id] = result

        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        return [(result_map[doc_id], rrf_scores[doc_id]) for doc_id in sorted_ids]

    def _rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        """Re-rank results using CrossEncoder for improved relevance."""
        if not self.reranker or not results:
            return results[:top_k]

        pairs = [(query, result.text) for result in results]

        try:
            start = time.perf_counter()
            scores = self.reranker.predict(pairs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info(f"CrossEncoder reranked {len(pairs)} candidates in {elapsed_ms:.1f}ms")

            scored_results = list(zip(results, scores))
            scored_results.sort(key=lambda x: x[1], reverse=True)

            reranked = []
            for result, ce_score in scored_results[:top_k]:
                normalized_score = max(0.0, min(1.0, (ce_score + 5) / 10))
                reranked.append(SearchResult(
                    id=result.id,
                    text=result.text,
                    citation=result.citation,
                    citation_id=result.citation_id,
                    score=normalized_score,
                    metadata=result.metadata,
                ))

            return reranked

        except Exception as e:
            logger.warning(f"Re-ranking failed, returning original results: {e}")
            return results[:top_k]

    def _extract_regulation_ids(self, results: list[SearchResult]) -> set[str]:
        """Extract unique regulation IDs from search result payloads."""
        reg_ids: set[str] = set()
        for r in results:
            jenis = r.metadata.get("jenis_dokumen", "")
            nomor = r.metadata.get("nomor", "")
            tahun = r.metadata.get("tahun", "")
            if jenis and nomor and tahun:
                reg_ids.add(f"{jenis.lower()}_{nomor}_{tahun}")
        return reg_ids

    def _boost_with_kg(
        self,
        candidates: list[SearchResult],
        boost_factor: float = 1.15,
    ) -> list[SearchResult]:
        """Boost scores of candidates whose regulation is KG-related to top results."""
        if not self.knowledge_graph:
            return candidates

        source_reg_ids = self._extract_regulation_ids(candidates[:5])
        if not source_reg_ids:
            return candidates

        related_reg_ids: set[str] = set()
        for reg_id in source_reg_ids:
            try:
                related = self.knowledge_graph.get_related_regulations(
                    reg_id, max_hops=1, timeout_ms=200
                )
                for node in related:
                    node_id = node.get("id", "")
                    if node_id:
                        related_reg_ids.add(node_id)
            except Exception as e:
                logger.debug(f"KG traversal failed for {reg_id}: {e}")

        if not related_reg_ids:
            return candidates

        boosted: list[SearchResult] = []
        for r in candidates:
            jenis = r.metadata.get("jenis_dokumen", "")
            nomor = r.metadata.get("nomor", "")
            tahun = r.metadata.get("tahun", "")
            cand_reg_id = f"{jenis.lower()}_{nomor}_{tahun}" if (jenis and nomor and tahun) else ""

            if cand_reg_id and cand_reg_id in related_reg_ids:
                boosted.append(SearchResult(
                    id=r.id, text=r.text, citation=r.citation,
                    citation_id=r.citation_id,
                    score=r.score * boost_factor,
                    metadata=r.metadata,
                ))
            else:
                boosted.append(r)

        boosted.sort(key=lambda x: x.score, reverse=True)
        return boosted

    def _boost_with_authority(self, candidates: list[SearchResult]) -> list[SearchResult]:
        """Boost/penalize candidates based on document type authority hierarchy."""
        AUTHORITY_MULTIPLIERS: dict[str, float] = {
            "UU": 1.50, "PP": 1.20, "Perpres": 1.10, "Permen": 1.05, "Perda": 0.60,
        }

        boosted: list[SearchResult] = []
        for r in candidates:
            jenis = r.metadata.get("jenis_dokumen", "")
            multiplier = AUTHORITY_MULTIPLIERS.get(jenis, 1.00)
            boosted.append(SearchResult(
                id=r.id, text=r.text, citation=r.citation,
                citation_id=r.citation_id, score=r.score * multiplier,
                metadata=r.metadata,
            ))

        boosted.sort(key=lambda x: x.score, reverse=True)
        return boosted

    def _is_national_law_query(self, query: str) -> bool:
        """Return True if query is clearly about national legislation."""
        q = query.lower()
        return any(kw in q for kw in self._NATIONAL_LAW_KEYWORDS)

    def _prioritize_national_docs(
        self,
        candidates: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        """When no reranker and query is national-law, put UU/PP/Perpres/Permen first."""
        national_types = {"UU", "PP", "Perpres", "Permen"}
        national = [r for r in candidates if r.metadata.get("jenis_dokumen") in national_types]
        regional = [r for r in candidates if r.metadata.get("jenis_dokumen") not in national_types]
        return (national + regional)[:top_k * 2]

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        dense_weight: float = 0.6,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        filter_conditions: dict[str, Any] | None = None,
        use_reranking: bool = True,
        expand_queries: bool = True,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        """
        Perform hybrid search combining dense and sparse retrieval.

        Uses RRF to merge results, optionally followed by CrossEncoder re-ranking.
        """
        if use_reranking and self.reranker:
            rerank_multiplier = 3
        elif not self.reranker:
            rerank_multiplier = 4
        else:
            rerank_multiplier = 2
        if dense_top_k is None:
            dense_top_k = top_k * rerank_multiplier
        if sparse_top_k is None:
            sparse_top_k = top_k * rerank_multiplier

        # Legal reference auto-detection
        auto_detected_filter: dict[str, Any] | None = None
        if filter_conditions is None:
            auto_detected_filter = self.detect_legal_references(query)
            if auto_detected_filter:
                filter_conditions = auto_detected_filter

        # Get query variants
        if expand_queries:
            queries = self.expand_query(query)
        else:
            queries = [query]

        # Collect results from all query variants
        all_dense_results: list[SearchResult] = []
        all_sparse_results: list[SearchResult] = []

        for q in queries:
            dense_results = self.dense_search(q, top_k=dense_top_k, filter_conditions=filter_conditions)
            sparse_results = self.sparse_search(q, top_k=sparse_top_k)
            all_dense_results.extend(dense_results)
            all_sparse_results.extend(sparse_results)

        # Filter fallback
        if auto_detected_filter and not all_dense_results:
            filter_conditions = None
            all_dense_results = []
            for q in queries:
                dense_results = self.dense_search(q, top_k=dense_top_k, filter_conditions=None)
                all_dense_results.extend(dense_results)

        # Deduplicate
        def dedup(results: list[SearchResult]) -> list[SearchResult]:
            best: dict[int, SearchResult] = {}
            for r in results:
                if r.id not in best or r.score > best[r.id].score:
                    best[r.id] = r
            return sorted(best.values(), key=lambda x: x.score, reverse=True)

        dense_deduped = dedup(all_dense_results)
        sparse_deduped = dedup(all_sparse_results)

        # Fuse with RRF
        fused = self._rrf_fusion(dense_deduped, sparse_deduped)

        candidates = []
        for result, rrf_score in fused[:top_k * 2]:
            candidates.append(SearchResult(
                id=result.id, text=result.text, citation=result.citation,
                citation_id=result.citation_id, score=rrf_score,
                metadata=result.metadata,
            ))

        # Apply boosting
        candidates = self._boost_with_kg(candidates)
        candidates = self._boost_with_authority(candidates)

        if not self.reranker and self._is_national_law_query(query):
            candidates = self._prioritize_national_docs(candidates, top_k)

        if min_score is not None:
            candidates = [r for r in candidates if r.score >= min_score]

        if use_reranking and self.reranker:
            return self._rerank(query, candidates, top_k)

        return candidates[:top_k]

    def search_by_document_type(
        self,
        query: str,
        jenis_dokumen: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Search within a specific document type."""
        return self.hybrid_search(
            query=query,
            top_k=top_k,
            filter_conditions={"jenis_dokumen": jenis_dokumen},
        )

    def get_stats(self) -> dict[str, Any]:
        """Get retriever statistics."""
        collection_info = self.client.get_collection(self.collection_name)
        return {
            "collection_name": self.collection_name,
            "total_documents": collection_info.points_count,
            "corpus_loaded": len(self._corpus),
            "bm25_initialized": self._bm25 is not None,
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dim": EMBEDDING_DIM,
        }
