# Classic Information Retrieval

Search engines are built on an inverted index, which maps each term to the list of documents that contain it. Queries are answered by intersecting or scoring these postings lists instead of scanning every document.

## Term weighting

In the vector space model, documents and queries are vectors of term weights. TF-IDF weighting multiplies a term's frequency in a document by its inverse document frequency, so rare terms count more than common ones. The idea of inverse document frequency was introduced by Karen Spärck Jones in 1972.

Okapi BM25 grew out of the Okapi retrieval system at City University, London, developed by Stephen Robertson and colleagues in the 1990s. Its parameter k1 controls how quickly term-frequency gains saturate, and b controls document length normalisation; common defaults are k1 between 1.2 and 2.0 and b = 0.75.

## Evaluation

Classic retrieval evaluation uses precision, the fraction of retrieved documents that are relevant, and recall, the fraction of relevant documents that are retrieved. Since 1992 the Text REtrieval Conference (TREC), run by NIST, has provided shared test collections for comparing systems.
