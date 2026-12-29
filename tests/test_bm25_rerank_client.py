"""The reranking client: one fetch per query, pages served from the reranked
list, and a loud failure when the pipeline did not rerank. No network."""
import pytest

from geniie_lab.dataclasses.description import ToolDescription
from geniie_lab.services.opensearch.opensearch_client_bm25_rerank import (
    OpenSearchClientBM25Rerank,
    RerankError,
)

DEPTH = 10


class FakeOpenSearch:
    """Answers the two requests the client makes: the reranked search (has a
    search pipeline) and the first-stage order check (has none)."""

    def __init__(self, n_docs=DEPTH, rerank=True, total=1234):
        self.calls = []
        self.n_docs = n_docs
        self.rerank = rerank
        self.total = total

    def search(self, index, body, params=None):
        self.calls.append({"index": index, "body": body, "params": params})
        first_stage = [f"d{i}" for i in range(1, self.n_docs + 1)]
        reranked = params is not None and self.rerank
        order = list(reversed(first_stage)) if reranked else first_stage
        hits = [{"_score": float(len(order) - pos),
                 "_source": {"docid": d, "title": f"Title {d}", "text": f"text of {d}"},
                 "highlight": {"text": [f"snippet of {d}"]}}
                for pos, d in enumerate(order)]
        return {"hits": {"total": {"value": self.total if hits else 0}, "hits": hits}}


def make_client(fake, depth=DEPTH):
    # The constructor opens a dataset and a connection; neither is under test.
    client = object.__new__(OpenSearchClientBM25Rerank)
    client.client = fake
    client.index_name = "idx"
    client.rerank_pipeline = "my_pipeline"
    client.rerank_depth = depth
    client._cached_query = None
    client._cached = (0, [])
    return client


def rerank_calls(fake):
    return [c for c in fake.calls if c["params"]]


def test_request_keeps_document_fields_and_names_the_pipeline():
    fake = FakeOpenSearch()
    make_client(fake).search_index_with_snippets("q", start=0, size=5)
    call = rerank_calls(fake)[0]
    assert call["params"] == {"search_pipeline": "my_pipeline"}
    assert call["body"]["size"] == DEPTH and call["body"]["from"] == 0
    assert {"title", "text"} <= set(call["body"]["_source"])
    assert call["body"]["ext"]["rerank"]["query_context"]["query_text"] == "q"


def test_pages_come_from_one_reranked_fetch():
    fake = FakeOpenSearch()
    client = make_client(fake)
    page1 = client.search_index_with_snippets("q", start=0, size=4)
    page2 = client.search_index_with_snippets("q", start=4, size=4)
    assert len(rerank_calls(fake)) == 1
    assert [r.docid for r in page1.results] == ["d10", "d9", "d8", "d7"]
    assert [r.docid for r in page2.results] == ["d6", "d5", "d4", "d3"]
    assert [r.ranking for r in page2.results] == [5, 6, 7, 8]


def test_new_query_fetches_again():
    fake = FakeOpenSearch()
    client = make_client(fake)
    client.search_index_with_snippets("q1", start=0, size=4)
    client.search_index_with_snippets("q2", start=0, size=4)
    assert [c["body"]["ext"]["rerank"]["query_context"]["query_text"]
            for c in rerank_calls(fake)] == ["q1", "q2"]


def test_past_the_rerank_depth_is_an_empty_page():
    fake = FakeOpenSearch()
    client = make_client(fake)
    last = client.search_index_with_snippets("q", start=8, size=4)
    beyond = client.search_index_with_snippets("q", start=DEPTH, size=4)
    assert [r.docid for r in last.results] == ["d2", "d1"]
    assert beyond.results == []
    assert last.hits == DEPTH  # not the index total: nothing lies past the depth


def test_scores_keep_the_list_order_even_when_the_reranker_ties():
    fake = FakeOpenSearch()
    original = fake.search

    def tied(index, body, params=None):
        response = original(index, body, params)
        if params:
            for hit in response["hits"]["hits"]:
                hit["_score"] = 1.5
        return response

    fake.search = tied
    serp = make_client(fake).search_index_with_snippets("q", start=0, size=DEPTH)
    scores = [r.score for r in serp.results]
    assert scores == sorted(scores, reverse=True) and len(set(scores)) == DEPTH


def test_unchanged_order_raises():
    client = make_client(FakeOpenSearch(rerank=False))
    with pytest.raises(RerankError, match="first-stage order"):
        client.search_index_with_snippets("q", start=0, size=5)


def test_failed_fetch_is_not_cached():
    fake = FakeOpenSearch(rerank=False)
    client = make_client(fake)
    with pytest.raises(RerankError):
        client.search_index_with_snippets("q", start=0, size=5)
    fake.rerank = True
    assert len(client.search_index_with_snippets("q", start=0, size=5).results) == 5


def test_few_results_skip_the_order_check():
    fake = FakeOpenSearch(n_docs=2, rerank=False)
    serp = make_client(fake).search_index_with_snippets("q", start=0, size=5)
    assert len(serp.results) == 2 and len(fake.calls) == 1


def test_no_hits():
    serp = make_client(FakeOpenSearch(n_docs=0)).search_index_with_snippets("q")
    assert serp.hits == 0 and serp.results == []


def test_pages_are_copies():
    client = make_client(FakeOpenSearch())
    first = client.search_index_with_snippets("q", start=0, size=3)
    first.results[0].visited = True
    again = client.search_index_with_snippets("q", start=0, size=3)
    assert again.results[0].visited is False


def test_pipeline_name_is_required():
    with pytest.raises(ValueError, match="rerank_pipeline"):
        OpenSearchClientBM25Rerank(index_name="idx", dataset_name="unused",
                                   rerank_pipeline=None)


def test_ranker_label():
    plain = ToolDescription(name="t", ranking_model="bm25", index_name="i", description="d")
    reranked = ToolDescription(name="t", ranking_model="bm25_rerank", index_name="i",
                               description="d", rerank_pipeline="my_pipeline", rerank_depth=50)
    assert plain.ranker_label == "bm25"
    assert reranked.ranker_label == "bm25_rerank:my_pipeline@50"
