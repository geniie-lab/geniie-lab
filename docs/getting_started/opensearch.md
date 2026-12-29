# How to set up an OpenSearch client

See [OpenSearch Documentation](https://docs.opensearch.org/docs/latest/about/) to learn how to index the corpus of your test collection.

Once you indexed the corpus using opensearch, then set `ToolDescription` in `ExperimentSettings` in the runner scripts in `scripts` folder. You can set `port` and `description` too.

```
tools=[
    ToolDescription(
        name="opensearch",
        ranking_model="bm25",
        index_name="aquaint_bm25",
        port=9200,
        description="It allows you to perform searches using keywords only and employs the BM25 ranking model to order results.",
    )
```

## How to compare multiple ranking models

You can list multiple `ToolDescription` in `ExperimentSettings`. Then the experiment will repeat the whole process across the ranking models.

```
tools=[
    ToolDescription(
        name="opensearch",
        ranking_model="bm25",
        index_name="aquaint_bm25",
        port=9200,
        description="It allows you to perform searches using keywords only and employs the BM25 ranking model to order results.",
    ),
    ToolDescription(
        name="opensearch",
        ranking_model="dpr",
        encode_model="sentence-transformers/msmarco-distilbert-base-tas-b",
        index_name="aquaint_dpr",
        port=9200,
        description="It allows you to perform searches using keywords only and employs the DPR ranking model to order results.",
    ),
    ToolDescription(
        name="opensearch",
        ranking_model="splade",
        encode_model="naver/splade-cocondenser-ensembledistil",
        index_name="aquaint_splade",
        port=9200,
        description="It allows you to perform searches using keywords only and employs the Splade ranking model to order results.",
    ),
```

## How to rerank BM25 results

Set `ranking_model="bm25_rerank"` to rerank the BM25 results with an OpenSearch [search pipeline](https://docs.opensearch.org/docs/latest/search-plugins/search-relevance/reranking-search-results/) that has a rerank processor, for example a cross-encoder served behind an ML connector. The pipeline must already exist on the server.

```
tools=[
    ToolDescription(
        name="opensearch",
        ranking_model="bm25_rerank",
        index_name="aquaint_bm25",
        rerank_pipeline="my_rerank_pipeline",
        rerank_depth=100,
        port=9200,
        description="It allows you to perform searches using keywords only and orders results with a neural reranker applied to BM25 results.",
    )
```

How it behaves:

- OpenSearch reranks only the results returned by one request. The client therefore fetches the top `rerank_depth` BM25 results once per query, reranks them in that request, and serves every result page from the reranked list, so page 2 continues page 1.
- A request past `rerank_depth` returns an empty result page.
- The index must hold the fields the pipeline's rerank processor reads (`title` and `text` here). If the pipeline hands back the BM25 order unchanged, the client raises `RerankError` instead of running a BM25 condition under a reranker's name.
- Output records name the ranker with its pipeline and depth, e.g. `bm25_rerank:my_rerank_pipeline@100`.
- The `description` is what GII is told about the tool. Whether it mentions the reranker is an experimental choice: keep it identical to the BM25 tool's description when only the result order should differ between conditions.

