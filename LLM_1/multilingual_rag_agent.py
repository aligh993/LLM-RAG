# -*- coding: utf-8 -*-
# @author: ALI GHANBARI 
# @email: alighanbari446@gmail.com

"""
A professional and comprehensive example of a Retrieval-Augmented Generation (RAG)
agent that supports both English and Persian.

This agent features:
- Conversational memory to handle follow-up questions.
- Self-awareness to cite sources for its answers.
- Multilingual capabilities (English/Persian) for queries and responses.
- Efficient document indexing and retrieval using FAISS.
- Integration with Hugging Face models for embeddings and generation.
"""

import os
import shutil
from langchain.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFacePipeline  # Placeholder for LLM
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langdetect import detect, LangDetectException
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# --- Configuration ---
# Note: For a real-world scenario, use a more powerful model.
# For this example, we use a smaller model to keep it runnable on most systems.
# A good multilingual embedding model is 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# A smaller generative model for demonstration purposes.
# For high-quality generation, consider models like Falcon, Llama, or GPT variants.
LLM_MODEL_NAME = "gpt2" # Replace with a more powerful multilingual model if available
KNOWLEDGE_BASE_DIR = "knowledge_base"
VECTOR_STORE_DIR = "vector_store"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class MultilingualRAGAgent:
    """
    An intelligent RAG agent with memory and multilingual capabilities.
    """

    def __init__(self):
        """
        Initializes the agent, loading all necessary components.
        """
        print("Initializing RAG Agent...")
        self.embeddings = self._load_embedding_model()
        self.vector_store = self._load_or_create_vector_store()
        self.llm = self._load_llm()
        self.memory = self._initialize_memory()
        self.conversation_chain = self._initialize_conversation_chain()
        self.last_response_sources = None
        print("Initialization complete. Agent is ready.")

    def _load_embedding_model(self):
        """Loads the sentence transformer model for embeddings."""
        print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} on {DEVICE}")
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={'device': DEVICE}
        )

    def _load_or_create_vector_store(self):
        """
        Loads the FAISS vector store from disk if it exists, otherwise
        creates it from the documents in the knowledge base.
        """
        if os.path.exists(VECTOR_STORE_DIR):
            print(f"Loading existing vector store from '{VECTOR_STORE_DIR}'...")
            return FAISS.load_local(VECTOR_STORE_DIR, self.embeddings, allow_dangerous_deserialization=True)
        else:
            print(f"Creating new vector store from documents in '{KNOWLEDGE_BASE_DIR}'...")
            return self._create_vector_store()

    def _create_vector_store(self):
        """
        Creates a new vector store by processing documents.
        """
        if not os.path.exists(KNOWLEDGE_BASE_DIR) or not os.listdir(KNOWLEDGE_BASE_DIR):
            print(f"Error: Knowledge base directory '{KNOWLEDGE_BASE_DIR}' is empty or does not exist.")
            print("Please create it and add .txt files.")
            exit()
            
        loader = DirectoryLoader(
            KNOWLEDGE_BASE_DIR,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={'autodetect_encoding': True}
        )
        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)  # chunk_size=500, chunk_overlap=50
        docs = text_splitter.split_documents(documents)
        
        print(f"Indexing {len(docs)} document chunks...")
        vector_store = FAISS.from_documents(docs, self.embeddings)
        vector_store.save_local(VECTOR_STORE_DIR)
        print("Indexing complete.")
        return vector_store

    def _load_llm(self):
        """
        Loads the Large Language Model for generation.
        This is a placeholder. For real use, you'd want a more powerful,
        potentially API-based or locally hosted large model.
        """
        print(f"Loading LLM: {LLM_MODEL_NAME} on {DEVICE}")
        # Using a Hugging Face pipeline as a simple example
        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_NAME)
        
        # Note: The pipeline device needs to be specified correctly.
        # For GPU: device=0, for CPU: device=-1
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
            device=0 if DEVICE == "cuda" else -1
        )
        return HuggingFacePipeline(pipeline=pipe)

    def _initialize_memory(self):
        """Initializes the conversational memory buffer."""
        return ConversationBufferMemory(
            memory_key='chat_history',
            return_messages=True,
            output_key='answer' # Ensure the output key matches
        )

    def _initialize_conversation_chain(self):
        """Initializes the main conversational retrieval chain."""
        return ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 1}), # Retrieve top 1 chunks
            memory=self.memory,
            return_source_documents=True,
            # Custom prompts to handle multilingual behavior
            combine_docs_chain_kwargs={"prompt": self._get_qa_prompt()}
        )

    def _get_qa_prompt(self):
        """
        Creates a custom prompt template that instructs the model on how to behave.
        This is crucial for defining the agent's persona and rules.
        """
        from langchain.prompts import PromptTemplate
        
        # A template that works for both languages.
        # It's better to dynamically switch templates based on detected language in a more advanced setup.
        template = """
        You are a smart, respectful, and helpful AI assistant.
        Use the following pieces of context and the chat history to answer the question at the end.
        Your primary goal is to provide accurate answers based ONLY on the provided context.
        If the context doesn't contain the answer, state that you don't have enough information and do not try to make up an answer.
        Always answer in the same language as the user's question.
        
        CONTEXT:
        {context}
        
        CHAT HISTORY:
        {chat_history}
        
        QUESTION:
        {question}
        
        ANSWER (in the same language as the question):
        """
        return PromptTemplate(
            template=template, input_variables=["context", "chat_history", "question"]
        )

    def ask(self, query: str):
        """
        Processes a user query and returns the agent's response.
        """
        try:
            lang = detect(query)
        except LangDetectException:
            lang = "en" # Default to English if detection fails

        print(f"Detected language: {'Persian' if lang == 'fa' else 'English'}")

        # The chain handles prompt formatting, retrieval, and generation
        result = self.conversation_chain({"question": query})
        
        # Store sources for introspection
        self.last_response_sources = result.get('source_documents', [])
        
        return result['answer']

    def get_last_sources(self):
        """
        Returns the source documents used for the last generated answer.
        """
        if not self.last_response_sources:
            return "I haven't answered any questions yet, or no sources were used for the last response."

        response = "I formulated my previous answer based on the following context:\n"
        for i, doc in enumerate(self.last_response_sources):
            source_name = os.path.basename(doc.metadata.get('source', 'Unknown'))
            response += f"\n--- [Source {i+1} from '{source_name}'] ---\n"
            response += doc.page_content[:300] + "...\n" # Show a snippet
        return response

    def reset_memory(self):
        """Clears the conversation history."""
        self.memory.clear()
        return "My memory has been cleared. How can I help you start a new conversation?"

def setup_knowledge_base():
    """
    Creates a dummy knowledge base for demonstration if it doesn't exist.
    """
    if not os.path.exists(KNOWLEDGE_BASE_DIR):
        print("Creating a sample knowledge base...")
        os.makedirs(KNOWLEDGE_BASE_DIR)
        
        # English document
        with open(os.path.join(KNOWLEDGE_BASE_DIR, "solar_system_en.txt"), "w", encoding="utf-8") as f:
            f.write("""
            Our solar system is a vast and fascinating place. It is located in the Milky Way galaxy.
            The largest planet in our solar system is Jupiter. It is a gas giant and is more than twice as massive as all the other planets combined.
            Mars, known as the Red Planet, has a thin atmosphere composed mainly of carbon dioxide.
            Earth is the only planet known to harbor life.
            """)
            
        # Persian document
        with open(os.path.join(KNOWLEDGE_BASE_DIR, "solar_system_fa.txt"), "w", encoding="utf-8") as f:
            f.write("""
            منظومه شمسی ما مکانی وسیع و شگفت‌انگیز است. این منظومه در کهکشان راه شیری قرار دارد.
            مشتری (Jupiter) بزرگترین سیاره در منظومه شمسی ما است. این سیاره یک غول گازی است که عمدتاً از هیدروژن و هلیوم تشکیل شده است و جرم آن بیش از دو برابر مجموع جرم تمام سیارات دیگر است.
            مریخ که به سیاره سرخ معروف است، جو نازکی دارد که عمدتاً از دی اکسید کربن تشکیل شده است.
            زمین تنها سیاره‌ای است که حیات در آن وجود دارد.
            """)
        print("Sample knowledge base created.")

def main():
    """
    Main loop for interacting with the agent via the command line.
    """
    setup_knowledge_base()
    agent = MultilingualRAGAgent()
    
    print("\n--- Multilingual RAG Agent ---")
    print("Type 'exit' to quit.")
    print("Type 'reset' to clear conversation memory.")
    print("Type 'what was your source?' or 'منبع شما چه بود؟' to see the last answer's sources.")
    print("---------------------------------\n")

    while True:
        try:
            query = input("You (English/Persian): ")
            if not query.strip():
                continue
            
            lower_query = query.lower().strip()
            
            if lower_query == "exit":
                print("Goodbye!")
                break
                
            if lower_query == "reset":
                print(f"Agent: {agent.reset_memory()}")
                continue
                
            if lower_query in ["what was your source?", "منبع شما چه بود؟"]:
                print(f"Agent: {agent.get_last_sources()}")
                continue

            response = agent.ask(query)
            print(f"Agent: {response.strip()}")

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
            # In case of an error, it might be good to offer to reset or exit
            # For simplicity, we just print the error here.

if __name__ == "__main__":
    # Clean up old vector store for a fresh start in this example
    if os.path.exists(VECTOR_STORE_DIR):
        print("Removing old vector store for a clean run...")
        shutil.rmtree(VECTOR_STORE_DIR)
        
    main()
