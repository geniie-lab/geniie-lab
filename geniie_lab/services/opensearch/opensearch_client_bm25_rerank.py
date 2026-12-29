# Standard library
from dataclasses import replace
from typing import List, Optional, Tuple

# Local application imports
from geniie_lab.dataclasses.serp import SearchResultItem, Serp
from geniie_lab.services.opensearch.opensearch_client_bm25 import OpenSearchClientBM25


class RerankError(RuntimeError):
    """The rerank pipeline did not rerank the first-stage results."""


class OpenSearchClientBM25Rerank(OpenSearchClientBM25):
    """
    BM25 first stage, reranked by an OpenSearch search pipeline (for example a
    cross-encoder behind an ML connector).

    OpenSearch reranks only the hits returned by one request. A request per
    result page would therefore rerank each page on its own, and page 2 would
    not continue page 1. This client fetches the top `rerank_depth` results
    once per query, reranks them in that one request, and serves every result
    page from the reranked list. Requests past `rerank_depth` return an empty
    result page.
    """

    # Below this many results an unchanged order is not evidence of anything.
    _MIN_RESULTS_FOR_ORDER_CHECK = 5

    def __init__(
        self,
        index_name: str,
        dataset_name: str,
        rerank_pipeline: str,
        rerank_depth: int = 100,
        host: str = "localhost",
        port: int = 9200,
        http_auth: Optional[tuple[str, str]] = None,
        use_ssl: bool = True,
    ):
        if not rerank_pipeline:
            raise ValueError(
                "ranking_model 'bm25_rerank' needs ToolDescription.rerank_pipeline, "
                "the name of an OpenSearch search pipeline with a rerank processor")
        if rerank_depth < 1:
            raise ValueError("rerank_depth must be at least 1")
        super().__init__(index_name=index_name, dataset_name=dataset_name, host=host,
                         port=port, http_auth=http_auth, use_ssl=use_ssl)
        self.rerank_pipeline = rerank_pipeline
        self.rerank_depth = rerank_depth
        # One query at a time: a session pages through one query before it
        # issues the next, so a single-entry cache is enough.
        self._cached_query: Optional[str] = None
        self._cached: Tuple[int, List[SearchResultItem]] = (0, [])

    def _first_stage_query(self, query: str) -> dict:
        return {"multi_match": {"query": query, "fields": ["title", "text"]}}

    def _fetch_reranked(self, query: str) -> Tuple[int, List[SearchResultItem]]:
        search_body = {
            "from": 0,
            "size": self.rerank_depth,
            # The rerank processor reads its document fields from the returned
            # _source. If they are filtered out, it returns the first-stage
            # order without an error, so title and text must stay in.
            "_source": ["docid", "title", "text"],
            "query": self._first_stage_query(query),
            "highlight": {"fields": {"text": {"type": "plain", "fragment_size": 150, "number_of_fragments": 1}}},
            "ext": {"rerank": {"query_context": {"query_text": query}}},
        }
        response = self.client.search(
            index=self.index_name, body=search_body,
            params={"search_pipeline": self.rerank_pipeline})
        total_hits = response.get("hits", {}).get("total", {}).get("value", 0)
        hits = response.get("hits", {}).get("hits", [])
        if total_hits == 0 or not hits:
            return 0, []

        items: List[SearchResultItem] = []
        for rank, hit in enumerate(hits, start=1):
            src = hit.get("_source", {})
            raw_snippets = hit.get("highlight", {}).get("text", [src.get("text", "")[:150]])
            snippet_text = " ... ".join(self.clean_text(s) for s in raw_snippets)
            items.append(SearchResultItem(
                ranking=rank,
                docid=src.get("docid"),
                title=self.clean_text(src.get("title", "No Title")),
                snippet=snippet_text,
                # Reranker scores can tie. Evaluation orders a run by score,
                # so a tie would let it reorder what the searcher saw; the
                # rank-sized offset keeps the score order equal to the list
                # order without changing which document scored higher.
                score=(hit.get("_score") or 0.0) - rank * 1e-9,
            ))

        self._check_order_changed(query, [item.docid for item in items])
        # No more than rerank_depth results exist as far as the searcher can
        # page, whatever the index holds.
        return min(total_hits, len(items)), items

    def _check_order_changed(self, query: str, reranked_docids: List[str]) -> None:
        """Fail loudly when the pipeline handed back the first-stage order.

        A rerank processor that cannot read its document fields, or a pipeline
        without a rerank processor, returns BM25 order and no error. An
        experiment would then run a BM25 condition under a reranker's name.
        """
        if len(reranked_docids) < self._MIN_RESULTS_FOR_ORDER_CHECK:
            return
        response = self.client.search(index=self.index_name, body={
            "from": 0,
            "size": self.rerank_depth,
            "_source": ["docid"],
            "query": self._first_stage_query(query),
        })
        first_stage = [hit.get("_source", {}).get("docid")
                       for hit in response.get("hits", {}).get("hits", [])]
        if first_stage == reranked_docids:
            raise RerankError(
                f"search pipeline '{self.rerank_pipeline}' returned the first-stage order "
                f"unchanged for query {query!r} ({len(reranked_docids)} results); "
                "check that the pipeline has a rerank processor and that its document "
                "fields exist in the index")

    def search_index_with_snippets(
        self,
        query: str,
        start: int = 0,
        size: int = 10
    ) -> Serp:
        if query != self._cached_query:
            # Set the cache only after a successful fetch, so a failed request
            # is retried rather than served as an empty list.
            self._cached = self._fetch_reranked(query)
            self._cached_query = query
        hits, items = self._cached
        if hits == 0:
            return Serp(hits=0, results=[])
        # Copies: the runner marks visited results on the items it is given.
        page = [replace(item) for item in items[start:start + size]]
        return Serp(hits=hits, results=page)
