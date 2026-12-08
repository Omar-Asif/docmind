# Word Embeddings

Word embeddings represent each word as a dense vector, typically with 100 to 300 dimensions, learned so that words used in similar contexts get similar vectors. A famous example is the analogy king - man + woman ≈ queen.

## Methods

word2vec, published by Mikolov and colleagues at Google in 2013, learns vectors with two shallow architectures: continuous bag-of-words (CBOW), which predicts a word from its context, and skip-gram, which predicts the context from a word. GloVe, from Pennington, Socher and Manning at Stanford in 2014, fits vectors to global word co-occurrence statistics. fastText, released by Facebook AI Research in 2016, builds word vectors from character n-grams, which helps with rare words and morphologically rich languages.

## Limitations

Static embeddings give a word one vector regardless of context, so the river sense and the money sense of "bank" share a representation. Contextual models such as ELMo (2018) produce a different vector for each occurrence of a word.
