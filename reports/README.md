# Measurement reports

Reports in this directory are generated artifacts tied to a corpus manifest, commit, command,
and machine. Regenerate them before making performance or relevance claims.

- `public-benchmark.json`: local linear/BM25/vector/hybrid latency, memory, and throughput
- `relevance-silver.json`: held-out Precision@10, MRR, and NDCG@10 from explicitly non-human
  title-overlap labels
- `locust_stats.csv`: distributed HTTP load-test results
- `service-validation.json`: distributed service, memory, cache, snapshot, and CRUD probes
