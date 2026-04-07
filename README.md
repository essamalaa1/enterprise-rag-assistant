# 🏢 Insurellm RAG Assistant

A local Retrieval-Augmented Generation (RAG) assistant designed for **Insurellm**. This project leverages a 4-bit quantized LLaMA 3.2 model, Hugging Face embeddings, and ChromaDB to ingest company documents and provide accurate, context-aware answers through an interactive command-line interface.

## ✨ Features
* **Local LLM Execution:** Runs `meta-llama/Llama-3.2-3B-Instruct` locally using 4-bit quantization (NF4) via `bitsandbytes` to optimize VRAM usage.
* **Context-Aware Memory:** Maintains conversational history, dynamically combining prior user prompts with new questions for seamless multi-turn chats.
* **Automated Ingestion:** Scans a `knowledge-base` directory for Markdown (`.md`) files, splits them into manageable chunks, and vectorizes them into ChromaDB.
* **Evaluation Suite:** Includes a Jupyter notebook framework to evaluate retrieval performance using metrics like MRR (Mean Reciprocal Rank), NDCG, and Keyword Coverage across 150 test queries.
* **Interactive CLI:** A user-friendly control panel to manage database updates and launch the chat interface without unnecessary model loading overhead.

---

## 📂 Project Structure

knowledge-base/       # Place your markdown (.md) documents here (organized in subfolders)
vector_db/            # Automatically generated ChromaDB storage
main.py               # The main CLI entry point / Control Panel
ingest.py             # Logic for document loading, splitting, and vector embedding
answer.py             # LLM setup, pipeline configuration, and retrieval logic
RAG_Eval.ipynb        # Jupyter Notebook for testing and evaluating retrieval metrics
evaluation            # For Retrival evaluation Using Metrics
 ┣ eval.py
 ┣ test.py
 ┗ tests.jsonl


---

## 🛠️ Tech Stack
* **Framework:** LangChain
* **LLM:** `meta-llama/Llama-3.2-3B-Instruct` (via Hugging Face)
* **Embeddings:** `all-MiniLM-L6-v2` (Sentence Transformers)
* **Vector Store:** Chroma
* **Quantization:** `bitsandbytes` (4-bit NF4)
* **Evaluation:** Custom evaluation scripts for MRR and NDCG

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ installed and a CUDA-compatible GPU. You will also need access to the gated LLaMA 3.2 model on Hugging Face.

huggingface-cli login

### 2. Setup the Knowledge Base
Create a directory named `knowledge-base` in the root of your project. Organize your `.md` files into subfolders within it. The folder names will be used as document metadata (`doc_type`).

### 3. Usage
Run the main script to open the control panel:

python main.py

You will be presented with a menu:
1. **Update Knowledge Base (Run Ingest):** Parses the `knowledge-base` folder, chunks the text (500 characters with 200 overlap), and builds the Chroma vector database.
2. **Start Chat Interface (Run Answer):** Loads the 3B model (takes 1-3 minutes) and starts the interactive chat session. Type `quit` or `exit` to stop.
3. **Do Both:** Runs the ingestion process and immediately starts the chat.
4. **Exit:** Closes the application.

---

## 📊 Evaluation (`RAG_Eval.ipynb`)

The project includes an evaluation notebook to test the accuracy and retrieval capabilities of the RAG pipeline. It evaluates the system across 150 test questions categorized into various query types (e.g., `direct_fact`, `temporal`, `spanning`, `comparative`, `numerical`).

### Current Benchmark Results
Based on the latest evaluation run:
* **MRR (Mean Reciprocal Rank):** 0.1667
* **NDCG (Normalized Discounted Cumulative Gain):** 0.2942
* **Keyword Coverage:** 66.67%

### 💡 Analysis & Next Steps
The current metrics suggest that while the system is successfully finding some relevant information (evident by the ~66.6% keyword coverage), it struggles significantly with **ranking**. 

* An **MRR of ~0.167** implies that, on average, the first highly relevant chunk of text is appearing around the 6th position in the retrieved documents, rather than at the very top.
* An **NDCG of ~0.294** confirms that the overall quality of the ranking is poor; the most useful documents are getting buried under less relevant ones.

**Recommended Improvements to try:**
1. **Change the Embedding Model:** `all-MiniLM-L6-v2` is fast but very small. Upgrading to a more robust model like `BAAI/bge-large-en-v1.5` or `nomic-ai/nomic-embed-text-v1.5` could dramatically improve initial retrieval accuracy.
2. **Implement a Cross-Encoder (Reranker):** Since the keywords *are* being found but ranked poorly, fetching more documents initially (e.g., `k=20`) and then passing them through a Cross-Encoder (like `cross-encoder/ms-marco-MiniLM-L-6-v2`) to re-score and re-rank the top 5 for the LLM could significantly boost MRR and NDCG.
3. **Adjust Chunking Strategy:** The current `chunk_size=500` with `chunk_overlap=200` might be breaking apart context too aggressively. Experimenting with semantic chunking or larger chunk sizes (e.g., 1000/200) might preserve more context for the embedding model.

## 🎓 Acknowledgments
The document files used in the `knowledge-base` and the test data utilized for the evaluation framework (`RAG_Eval.ipynb`) were sourced from Ed Donner's educational courses.