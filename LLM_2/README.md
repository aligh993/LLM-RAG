# 🧠 LLM RAG Chatbot (Hybrid Retrieval & Phi-3)

A professional, enhanced **Retrieval-Augmented Generation (RAG) chatbot** built in Python. This project utilizes a sophisticated **Hybrid Retrieval** mechanism (BM25 + FAISS with reranking) for highly accurate context retrieval and leverages the **Microsoft Phi-3-mini-4k-instruct** Large Language Model for superior, contextual, and multilingual responses.

---

## ✨ Features

* **Hybrid Retrieval:** Combines **Sparse Retrieval** (BM25) and **Dense Retrieval** (FAISS vector search) to maximize document recall.
* **Re-ranking:** Uses a **Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to re-score and select the most relevant chunks from the hybrid search results, significantly improving final answer quality.
* **Advanced LLM:** Integrates the **`microsoft/Phi-3-mini-4k-instruct`** model for intelligent, instruction-following generation.
* **Multilingual Support:** Uses a multilingual embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) and the Phi-3 LLM to support both **English and Persian** (Farsi) queries and knowledge files.
* **Conversation Memory:** Maintains **chat history** for contextual follow-up questions.
* **Persistence:** Automatically **saves and loads the FAISS index** (`faiss_index_knowledge_base.pkl`) for fast re-initialization.
* **Command Line Interface (CLI):** Fully configurable via command-line arguments for easy execution and parameter tuning.
* **Fallback Correction:** The system includes a mechanism to gracefully handle low-relevance context by instructing the LLM to use its internal knowledge or a polite refusal, preventing grounded hallucinations.

---

## 🛠️ Requirements & Installation

### Prerequisites

* **Python 3.10+** (Recommended)
* A system with sufficient **RAM and VRAM** (GPU is highly recommended) to run the `microsoft/Phi-3-mini-4k-instruct` model.

### Installation Steps

1.  **Clone the repository** and navigate to the project directory.

    ```bash
    git clone https://github.com/aligh993/LLM-RAG.git
    cd LLM_2
    ```

2.  **Create a virtual environment** (recommended):

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Linux/macOS
    # venv\Scripts\activate   # On Windows
    ```

3.  **The `requirements.txt` file** with the necessary packages:

    ```text
    numpy
    scipy
    sentence-transformers
    faiss-cpu
    transformers
    torch
    rank_bm25
    langdetect
    ```

4.  **Install the dependencies** using pip:

    ```bash
    pip install -r requirements.txt
    ```
    *Note: For GPU acceleration, you should install the correct version of PyTorch with CUDA support **before** running the main installation.*

---

## 🚀 Usage

The chatbot is executed using the command line and requires specifying the knowledge files.

### 1. Prepare Knowledge Base

Place your knowledge documents (e.g., product manuals, internal reports, technical papers) in the project directory. For this example, we'll assume you have a file named `knowledge_base.txt`.

*If the specified file does not exist, the script will automatically create a small multilingual sample file for demonstration.*

### 2. Running the Chatbot

Run the script in your terminal, passing the path to your knowledge file(s):

```bash
python LLM_RAG_v1.py --knowledge-files knowledge_base.txt --llm-model microsoft/Phi-3-mini-4k-instruct
```

#### **Example Interactive Session**

```
$ python LLM_RAG_v1.py \--knowledge-files knowledge\_base.txt  
Created sample knowledge\_base.txt for demo.  
Loading LLM: microsoft/Phi-3-mini-4k-instruct... (This may take a moment)  
Indexing knowledge\_base.txt... Index saved to faiss\_index\_knowledge\_base.pkl.  
\--- Chatbot Ready (Type 'exit' or 'quit' to end) \---

You: What is RAG and why is it useful?  
Chatbot: RAG, which stands for Retrieval-Augmented Generation, is a technique that enhances Large Language Models (LLMs) by integrating external knowledge retrieval. It is useful because it reduces model hallucinations and provides more accurate, grounded answers by pulling in relevant information from your documents.

You: How do you build LLM?  
Chatbot: aligh993 builds LLM to understand the universe, with a dash of humor and unyielding truthfulness.

You: پایتون چیست؟ (What is Python?)  
Chatbot: پایتون یک زبان برنامه‌نویسی همه‌کاره است که در علم داده و هوش مصنوعی به طور گسترده استفاده می‌شود. خوانایی و سادگی آن برجسته است. (Python is a versatile programming language widely used in data science and AI. Its readability and simplicity are prominent.)

You: exit  
Goodbye\!
```

### ** 🖥️ Command Line Arguments**

You can customize the RAG behavior and models using these arguments:

| Argument | Description | Default Value (in LLM\_RAG\_v1.py) |
| :---- | :---- | :---- |
| \--knowledge-files | **(Required)** Path(s) to the text files to be used as a knowledge base. | \['knowledge\_base.txt'\] |
| \--llm-model | The Hugging Face model ID for the Large Language Model. | microsoft/Phi-3-mini-4k-instruct |
| \--embedding-model | The Sentence-Transformers model ID for text embedding. | paraphrase-multilingual-MiniLM-L12-v2 |
| \--reranker-model | The Cross-Encoder model ID for search result re-ranking. | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| \--index-file | Path to save/load the FAISS index file for persistence. | faiss\_index\_knowledge\_base.pkl |
| \--top-k | Number of documents to retrieve in the initial hybrid search step. | 5 |
| \--threshold | Relevance threshold (cosine similarity) for RAG context inclusion. | 0.4 |
| \--history-length | Max number of previous turns to keep in the conversation history. | 2 |

## **🏗️ Technical Architecture**

The RAG pipeline is implemented with a focus on maximizing retrieval accuracy:

1. **Indexing and Persistence:** Documents are loaded, chunked, and then indexed using both the **BM25** (Sparse) and **FAISS** (Dense) methods. The vector index is saved to a file to avoid re-indexing on subsequent runs.  
   * **BM25 Index** is created for keyword/sparse retrieval.  
   * **FAISS Index** is created from multilingual sentence embeddings for semantic/dense retrieval.  
1. **Hybrid Search:** At query time, the system performs a search on both the BM25 and FAISS indexes.  
2. **Reranking:** The combined set of retrieved documents is then passed to a **Cross-Encoder Reranker** which re-scores the relevance of each document-query pair, providing a more precise ranking than the initial retrieval scores.  
3. **Context Augmentation:** The top documents after reranking, which meet the defined relevance threshold, are used to augment a prompt template.  
4. **Generation:** The augmented prompt, including the user's question and relevant chat history, is sent to the **Phi-3 LLM** to generate a final, grounded response.

## **🤝 Contributing**

I welcome contributions\! Please feel free to open an issue for bug reports or feature requests, or submit a pull request with improvements.

## **📝 License**

This project is licensed under the **MIT License**.