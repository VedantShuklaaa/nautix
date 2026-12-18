# Retrieval-Augmented Generation
Retrieval-Augmented Generation (RAG) combines a retrieval component with a generator. A query is encoded into a dense vector, relevant documents are retrieved from an index, and the retrieved passages are supplied to a language model so its answer is grounded in external knowledge. This project follows the pipeline from the paper "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., 2021), with a simplified generation step.

---
# Rust Ownership
Rust manages memory through ownership rules checked at compile time. Every value has a single owner, ownership can be moved between variables, and values are dropped when their owner goes out of scope. Borrowing lets code reference a value without taking ownership; shared references are immutable and there can be only one mutable reference at a time.

---
# Embeddings and Cosine Similarity
An embedding maps text to a dense vector such that semantically similar texts have vectors pointing in similar directions. When vectors are normalized to unit length, the dot product equals cosine similarity, so retrieving the most similar documents reduces to exact maximum inner product search.

---
# Top-k Retrieval with a Min-Heap
A min-heap of size k keeps the best k scores in O(N log k) time and O(k) memory. For each candidate score, compare it with the heap's smallest element and replace that element when the candidate is better. Because ranking is all that generation needs, no softmax normalization over retrieval scores is required.

---
# Nautix
Nautix is a Rust implementation of a local RAG pipeline. Documents in knowledge.md are split into chunks, each chunk is embedded with fastembed, queries are encoded with the same model, the top 4 chunks are retrieved with a min-heap, and a prompt containing the retrieved context is sent to an LLM through the rig crate. DeepSeek is the default provider, with Anthropic and OpenAI selectable.
