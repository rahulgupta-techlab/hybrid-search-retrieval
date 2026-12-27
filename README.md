# Hybrid Search Retrieval

Keyword, semantic and hybrid search for RAG systems, plus a small benchmark to compare them.

> **The source code is private.** This page shows what the project does and how well it works.
> Code walkthroughs and a demo are available on request:
> [email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20hybrid-search-retrieval) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## What it does

- **BM25 keyword search**, implemented from scratch: strong on exact identifiers such as error codes and part numbers.
- **Semantic search** with embeddings: finds answers that use different words.
- **Hybrid search:** both result lists merged with Reciprocal Rank Fusion, which needs no tuning between the two scores.
- **Evaluation:** recall@k and MRR on labelled queries.

## Results

15 short technical documents and 12 labelled queries, mixing reworded questions with exact lookups such as an error code:

| retriever | embeddings | recall@3 | MRR |
| --- | --- | --- | --- |
| BM25 | none | 0.917 | 0.917 |
| semantic | offline hashing | 0.917 | 0.938 |
| hybrid | offline hashing | 0.917 | 0.938 |
| semantic | all-MiniLM-L6-v2 | 1.000 | 1.000 |
| hybrid | all-MiniLM-L6-v2 | 1.000 | 1.000 |

Keyword search misses reworded questions. Semantic embeddings fix that, and hybrid search keeps that quality while still guaranteeing exact identifiers are found. The dataset is deliberately small: the point is the method, not the absolute numbers.

## Tech stack

Python · NumPy · sentence-transformers

## Status

Complete. For large document sets the same approach works with FAISS, Qdrant or ChromaDB.

## Access to the code

The full source code is in a private repository. Access is given on request, read-only:
[email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20hybrid-search-retrieval) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## License

Copyright (c) 2026 Rahul Gupta. All rights reserved. See [LICENSE](LICENSE).
