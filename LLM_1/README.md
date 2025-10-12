# 🧠 Multilingual RAG Agent (English & Persian)

## **1\. ▶️ Overview**

This project implements a sophisticated, multilingual Retrieval-Augmented Generation (RAG) agent that understands and responds in both English and Persian. The agent is designed to be "smart" by incorporating conversation memory and a degree of self-awareness, allowing it to provide contextually relevant and accurate answers based on a provided knowledge base.

It leverages state-of-the-art Natural Language Processing (NLP) techniques, including vector embeddings for efficient document retrieval and a Large Language Model (LLM) for generating human-like responses.

## **2\. ✨ Core Features**

* **Multilingual Support**: Fully functional in both English and Persian. The agent automatically detects the query language and responds accordingly.  
* **Retrieval-Augmented Generation (RAG)**: The agent doesn't rely solely on its pre-trained knowledge. It first retrieves relevant information from a specified document set (your knowledge base) and uses that context to formulate a factually grounded response.  
* **Conversational Memory**: The agent remembers previous turns in the conversation, allowing for follow-up questions and a more natural, stateful interaction.  
* **Self-Awareness & Introspection**: The agent can explain its reasoning process. You can ask it *why* it gave a certain answer, and it will cite the sources from the knowledge base that it used.  
* **Modular & Extensible**: The code is organized into logical classes, making it easy to swap out different components, such as the embedding model, the vector store, or the LLM.  
* **Efficient Search**: Utilizes FAISS (Facebook AI Similarity Search) for fast and scalable semantic search over a large number of documents.  
* **Cross-lingual Retrieval**: The agent can retrieve relevant English documents even when the query is in Persian, and vice versa (depending on the quality of the multilingual embedding model).

## **3\. ℹ️ How It Works**

The agent's workflow is divided into two main phases: **Indexing** and **Inference**.

### **3.1. Indexing Phase**

1. **Load Documents**: The agent starts by loading a collection of text documents (in English or Persian) from a specified directory.  
2. **Chunk Documents**: Each document is split into smaller, semantically coherent chunks. This improves the precision of the retrieval process.  
3. **Generate Embeddings**: A sentence-transformer model is used to convert each text chunk into a high-dimensional vector (embedding). These embeddings capture the semantic meaning of the text.  
4. **Store in Vector DB**: The chunks and their corresponding embeddings are stored in a FAISS vector database. This database is indexed for extremely fast similarity searches.

### **3.2. Inference Phase (Answering a Query)**

1. **Receive Query**: The user provides a query in English or Persian.  
2. **Detect Language**: The agent determines the language of the query.  
3. **Generate Query Embedding**: The query is converted into a vector embedding using the same model from the indexing phase.  
4. **Semantic Search**: The FAISS database is searched to find the document chunks whose embeddings are most similar to the query embedding. These are the most relevant pieces of information from the knowledge base.  
5. **Augment Prompt**: A detailed prompt is constructed for the LLM. This prompt includes:  
   * The original user query.  
   * The relevant document chunks retrieved from the knowledge base.  
   * The recent conversation history (memory).  
   * A system instruction defining the agent's persona and rules.  
6. **Generate Response**: The augmented prompt is sent to the LLM, which generates a comprehensive and context-aware response in the detected language.  
7. **Update Memory**: The new query and its response are added to the agent's conversation memory.

## **4\. ⚙️ Technology Stack**

* **Python 3.8+**  
* **PyTorch**: For deep learning model inference.  
* **Hugging Face Transformers**: To access pre-trained language models (sentence-transformers for embeddings, and an LLM for generation).  
* **LangChain**: For document loading, chunking, and orchestrating the RAG pipeline.  
* **FAISS-CPU**: For efficient vector storage and similarity search.  
* **LangDetect**: For simple and fast language detection.

## **5\. 🛠️ Setup and Installation**

1. **Clone the repository:**  
   ```bash
   git clone https://github.com/aligh993/LLM-RAG.git
   cd LLM_1
   ```

2. **Create a virtual environment (recommended):**  
   ```bash
   python \-m venv venv  
   source venv/bin/activate  \# On Windows: venv\\Scripts\\activate
   ```

3. **Install the required packages:**  
   ```bash
   pip install \-r requirements.txt
   ```
   
   *Note: The `requirements.txt` file contain:*  
   ```text
   torch  
   transformers  
   langchain  
   sentence-transformers  
   faiss-cpu  
   langdetect
   ```

4. **Prepare your knowledge base:**  
   * Create a directory (e.g., knowledge\_base).  
   * Place your .txt files (in English or Persian) inside this directory.

## **6\. 🚀 How to Run the Agent**

You can interact with the agent via the command line.

1. **Run the main Python script:**  
   ```bash
   python multilingual\_rag\_agent.py
   ```

2. **Interact with the agent:**  
   * The script will first index the documents from your knowledge base.  
   * Once ready, you will see a prompt like You (English/Persian):.  
   * Type your question in either language and press Enter.  
   * To ask about the source of the last answer, type what was your source? or منبع شما چه بود؟.  
   * To reset the conversation memory, type reset.  
   * To quit the session, type exit.

## **7\. ☑️ Example Interaction**

**Knowledge Base Contains:** solar\_system\_en.txt, solar\_system\_fa.txt

```
Initializing RAG Agent...  
Creating new vector store from documents in 'knowledge\_base'...  
Indexing complete. Agent is ready.

You (English/Persian): What is the largest planet?  
Agent: The largest planet in our solar system is Jupiter. It is a gas giant and is more than twice as massive as all the other planets combined.

You (English/Persian): And what about in Persian?  
Agent: بزرگترین سیاره منظومه شمسی مشتری است. این یک غول گازی است و بیش از دو برابر تمام سیارات دیگر جرم دارد.

You (English/Persian): منبع شما چه بود؟  
Agent: I formulated my previous answer based on the following context from the document 'solar\_system\_fa.txt':  
\[Source 1\] مشتری (Jupiter) بزرگترین سیاره در منظومه شمسی ما است. این سیاره یک غول گازی است که عمدتاً از هیدروژن و هلیوم تشکیل شده است...

You (English/Persian): reset  
Agent: My memory has been cleared. How can I help you start a new conversation?

You (English/Persian): exit  
Goodbye\!

This example showcases the agent's ability to handle multilingual queries, maintain context, and cite its sources, demonstrating a truly smart and interactive experience.
```

## **🤝 Contributing**

I welcome contributions\! Please feel free to open an issue for bug reports or feature requests, or submit a pull request with improvements.

## **📝 License**

This project is licensed under the **MIT License**.