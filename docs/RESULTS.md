# Results

The final system was evaluated with nDCG@10 on a 29,014-query internal
benchmark and on the Kaggle public leaderboard.

| Final system | Internal nDCG@10 | Kaggle public |
|---|---:|---:|
| Final submitted reranking | **0.685417** | **0.68455** |

The released project includes the retriever and ranker adapters, training
configurations, fusion implementation, final reranking implementation, and
frozen ranking artifacts. Expected artifact identities and checksums are stored
in the
[`reproduction manifest`](../data/checkpoints/reproduction-manifest.json).
