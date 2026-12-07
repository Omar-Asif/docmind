# Retrieval-Augmented Generation (RAG)

Retrieval-augmented generation combines a retriever with a language model. Instead of relying only on knowledge stored in its weights, the model is given passages retrieved from a document collection and asked to answer using them. The term was introduced by Lewis et al. in 2020. RAG reduces hallucination, lets answers cite sources, and allows the knowledge base to be updated without retraining.

## Chunking

Documents are split into chunks small enough to embed and to fit in the prompt. A recursive splitter tries paragraph breaks first, then sentence breaks, then words. Overlap between neighbouring chunks keeps sentences that cross a boundary retrievable from either side.

## Sparse and dense retrieval

BM25 is a sparse, lexical ranking function based on term frequency, inverse document frequency and document length normalisation. It is strong for exact names, numbers and rare terms. Dense retrieval encodes queries and passages as vectors with a neural encoder and ranks by cosine similarity; it captures paraphrases and, with multilingual encoders, matches a question in one language to a passage in another.

## Hybrid search and Reciprocal Rank Fusion

Hybrid search runs both retrievers and merges their rankings. Reciprocal Rank Fusion (RRF), proposed by Cormack, Clarke and Buettcher in 2009, scores each document as the sum of 1 / (k + rank) over the input rankings, with k usually set to 60. RRF needs no score calibration, which matters because BM25 scores and cosine similarities are on different scales.

## Reranking and evaluation

A cross-encoder reranker reads the query and each candidate passage together and re-scores the top candidates more accurately than the first-stage retrievers. Retrieval quality is commonly measured with hit@k and mean reciprocal rank (MRR); answer quality with faithfulness (is every claim supported by the retrieved context?) and answer relevance.
