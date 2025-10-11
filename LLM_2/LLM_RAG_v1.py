# @author: ALI GHANBARI 
# @email: alighanbari446@gmail.com

import numpy as np
import logging
import argparse
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from rank_bm25 import BM25Okapi
from langdetect import detect
from collections import deque
import random # Added for the random quip

# Setup logging with file output for professionalism
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler("llm_rag_1.log"), logging.StreamHandler()])
logger = logging.getLogger(__name__)

class LLMRAGChatbot:
    """
    Professional, enhanced LLM RAG chatbot with hybrid retrieval, conversation history,
    and advanced multilingual LLM support (English/Persian+).
    
    - Hybrid Retrieval: BM25 + FAISS with reranking.
    - Memory: Tracks conversation history for contextual responses.
    - LLM: Upgraded to microsoft/Phi-3-mini-4k-instruct for superior intelligence.
    - Configurable: CLI options for flexibility.
    - Persistent: Saves/loads FAISS index.
    - **Fallback Corrected**: Explicitly uses internal LLM knowledge when RAG fails.
    """
    
    def __init__(self, knowledge_files, model_name_embedding="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                 model_name_llm="microsoft/Phi-3-mini-4k-instruct", reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
                 max_chunk_size=512, top_k=5, relevance_threshold=0.5, history_length=5,
                 device="cuda" if torch.cuda.is_available() else "cpu", index_file="faiss_index.pkl"):
        """
        Initialize with enhanced features.
        """
        self.device = device
        self.knowledge_files = [Path(f) for f in knowledge_files]
        for f in self.knowledge_files:
            if not f.exists():
                raise FileNotFoundError(f"Knowledge file not found: {f}")
        
        self.documents = self._load_and_chunk_documents(max_chunk_size)
        self.tokenized_docs = [doc.split() for doc in self.documents]  # For BM25
        self.bm25 = BM25Okapi(self.tokenized_docs)
        
        logger.info(f"Loading embedding model: {model_name_embedding}")
        self.embedding_model = SentenceTransformer(model_name_embedding, device=device)
        logger.info(f"Loading reranker model: {reranker_model}")
        self.reranker = CrossEncoder(reranker_model, device=device)
        
        logger.info(f"Loading LLM: {model_name_llm}")
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            model_name_llm, 
            # use_cache=False,
            trust_remote_code=False, 
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32 # Use bfloat16 for efficiency on supported GPUs
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_llm, trust_remote_code=True)
        # Set padding token for generation if not set (common for instruction models)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
        self.history_length = history_length
        self.conversation_history = deque(maxlen=history_length)  # For memory
        
        self.dimension = self.embedding_model.get_sentence_embedding_dimension()
        self.index_file = Path(index_file)
        self.index = self._build_or_load_vector_index()
        logger.info(f"Initialized LLMRAG with {len(self.documents)} chunks from {len(knowledge_files)} files.")
    
    def _load_and_chunk_documents(self, max_chunk_size):
        """Load multiple files and chunk."""
        chunks = []
        for file_path in self.knowledge_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    full_text = f.read()
                # Split by double newline for paragraphs, a good initial chunk
                raw_docs = [para.strip() for para in full_text.split('\n\n') if para.strip()]
                for doc in raw_docs:
                    words = doc.split()
                    # Further split long paragraphs by token count
                    for i in range(0, len(words), max_chunk_size):
                        chunk = ' '.join(words[i:i + max_chunk_size])
                        if len(chunk) > 20: # Ensure chunk is meaningful
                            chunks.append(chunk)
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
        logger.info(f"Loaded and chunked into {len(chunks)} chunks.")
        return chunks
    
    def _build_or_load_vector_index(self):
        """Build or load persistent FAISS index."""
        if self.index_file.exists():
            try:
                with open(self.index_file, 'rb') as f:
                    index = pickle.load(f)
                logger.info(f"Loaded FAISS index from {self.index_file}.")
                return index
            except Exception as e:
                logger.warning(f"Failed to load index: {e}. Rebuilding...")
        
        if not self.documents:
            logger.warning("No documents to index. FAISS index will be empty.")
            return faiss.IndexFlatIP(self.dimension)
            
        embeddings = self.embedding_model.encode(self.documents, convert_to_numpy=True, device=self.device)
        embeddings = embeddings.astype('float32')
        index = faiss.IndexFlatIP(self.dimension)
        faiss.normalize_L2(embeddings)
        index.add(embeddings)
        
        with open(self.index_file, 'wb') as f:
            pickle.dump(index, f)
        logger.info(f"Built and saved FAISS index to {self.index_file}.")
        return index
    
    def _retrieve(self, query):
        """Hybrid retrieval: BM25 + FAISS, with reranking."""
        try:
            # 1. BM25 keyword search
            bm25_scores = self.bm25.get_scores(query.split())
            bm25_indices = np.argsort(bm25_scores)[::-1][:self.top_k * 2]  # Get more for fusion
            
            # 2. FAISS semantic search
            query_embedding = self.embedding_model.encode([query], convert_to_numpy=True, device=self.device)
            query_embedding = query_embedding.astype('float32')
            faiss.normalize_L2(query_embedding)
            faiss_scores, faiss_indices = self.index.search(query_embedding, self.top_k * 2)
            
            # 3. Fuse results (Collect candidates and prepare for reranking)
            candidate_indices = set(bm25_indices).union(faiss_indices[0])
            candidates_for_rerank = [self.documents[i] for i in candidate_indices]
            
            if not candidates_for_rerank:
                logger.debug("No candidates found via hybrid search.")
                return []
            
            # 4. Rerank top candidates
            pairs = [[query, chunk] for chunk in candidates_for_rerank]
            rerank_scores = self.reranker.predict(pairs)
            
            # Combine chunk with its rerank score
            reranked = sorted(zip(candidates_for_rerank, rerank_scores), key=lambda x: x[1], reverse=True)[:self.top_k]
            
            # 5. Filter by threshold
            retrieved_chunks = [(chunk, score) for chunk, score in reranked if score >= self.relevance_threshold]
            logger.debug(f"Hybrid retrieved {len(retrieved_chunks)} relevant chunks.")
            return retrieved_chunks
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            return []
    
    def _generate_response(self, query, retrieved_chunks):
        """Generate with history, language detection, and fallback."""
        try:
            # Auto-detect language (robustness: default to English if detection fails)
            try:
                lang = detect(query)
            except:
                lang = 'en'
            logger.debug(f"Detected language: {lang}")
            
            # 1. Build prompt with history and context
            history_str = "\n".join([f"User: {h['query']}\nLLM: {h['response']}" for h in self.conversation_history])
            
            # Use Phi-3's instruction format: <|system|>, <|user|>, <|assistant|>
            system_prompt = (
                "You are LLM, an AI by aligh993. Be helpful, truthful, witty, and self-aware. "
                f"Your response must be in {lang.upper()}. "
                "Use the 'Retrieved Knowledge' ONLY if it is highly relevant. If not, draw from your general knowledge. "
                "Reference 'History' for context."
            )
            
            if retrieved_chunks:
                context = "\n\n".join([chunk[0] for chunk in retrieved_chunks])
                prompt = (
                    f"<|system|>{system_prompt}\n\n"
                    f"Retrieved Knowledge:\n{context}<|end|>\n"
                    f"<|user|>History:\n{history_str}\n\nUser Query: {query}<|end|>\n"
                    f"<|assistant|>"
                )
                logger.info("Generating response with RAG context.")
            else:
                prompt = (
                    f"<|system|>{system_prompt}<|end|>\n"
                    f"<|user|>History:\n{history_str}\n\nUser Query: {query}<|end|>\n"
                    f"<|assistant|>"
                )
                logger.info("Generating response using internal LLM knowledge (RAG fallback).")
            
            # 2. Generate response
            inputs = self.tokenizer(prompt, return_tensors="pt", max_length=4096, truncation=True, padding=True).to(self.device)
            
            with torch.no_grad():
                outputs = self.llm_model.generate(
                    **inputs,
                    max_new_tokens=300,
                    num_beams=4, # Slightly reduced beams for speed/less aggressive search
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 3. Clean and parse response
            # Only take the part after <|assistant|> or the last instruction marker
            if "<|assistant|>" in response:
                response = response.split("<|assistant|>", 1)[-1].strip()
            elif "LLM's Response:" in response:
                 response = response.split("LLM's Response:", 1)[-1].strip()
            
            # Add self-aware quip
            if random.random() > 0.6 and retrieved_chunks:
                response += " (Pulled from my enhanced neural archives finest!)"
            
            # 4. Update history
            self.conversation_history.append({"query": query, "response": response})
            
            return response
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return "Glitch in the matrix! Rephrase, and I'll quantum-leap back with an answer."
    
    def chat(self):
        """Interactive chat with enhanced features."""
        print("\n=== Enhanced LLMRAG: Professional AI Companion (Multilingual) ===")
        print("Hybrid RAG + Memory + Phi-3 LLM. Type 'exit' to end.\n")
        
        session_count = 0
        while True:
            try:
                query = input("You: ").strip()
                if query.lower() in ['exit', 'quit', 'goodbye']:
                    print("LLM: Farewell, explorer of the cosmos! 🚀")
                    break
                
                if not query:
                    print("LLM: Deep thoughts? Share them—I'm all ears (or algorithms).")
                    continue
                
                session_count += 1
                logger.info(f"Session {session_count}: Query - {query[:50]}...")
                
                retrieved = self._retrieve(query)
                
                if retrieved:
                    print(f"LLM (thinking): Hybrid search found {len(retrieved)} insights.")
                    for i, (chunk, score) in enumerate(retrieved, 1):
                        print(f"  {i}. [Score: {score:.4f}] {chunk[:80]}...") # Increased precision for score
                    print()
                else:
                    print("LLM (thinking): No relevant knowledge found. Using my vast internal knowledge!")
                    print()
                
                response = self._generate_response(query, retrieved)
                print(f"LLM: {response}\n")
                
            except KeyboardInterrupt:
                print("\nLLM: Pausing the universe? Type 'exit' to resume later.")
            except Exception as e:
                logger.error(f"Chat error: {e}")
                print("LLM: Cosmic error detected! Retrying my circuits—ask again.")


def parse_args():
    """CLI for professional configuration."""
    parser = argparse.ArgumentParser(description="Enhanced LLM RAG Chatbot")
    parser.add_argument("--knowledge_files", nargs="+", default=["knowledge_base.txt"], help="Knowledge file paths (multiple supported)")
    parser.add_argument("--llm_model", default="microsoft/Phi-3-mini-4k-instruct", help="LLM model name")
    parser.add_argument("--threshold", type=float, default=0.5, help="Relevance threshold")
    parser.add_argument("--top_k", type=int, default=5, help="Top K retrieved chunks")
    parser.add_argument("--history_length", type=int, default=5, help="Conversation history length")
    parser.add_argument("--index_file", default="faiss_index.pkl", help="FAISS index save file")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    # Create sample knowledge_base.txt if needed
    sample_file = args.knowledge_files[0]
    if not Path(sample_file).exists():
        sample_content = """Python is a versatile programming language widely used in data science and AI. It emphasizes readability and simplicity.

پایتون یک زبان برنامه‌نویسی همه‌کاره است که در علم داده و هوش مصنوعی به طور گسترده استفاده می‌شود. خوانایی و سادگی آن برجسته است.

RAG, or Retrieval-Augmented Generation, enhances LLMs by pulling in external knowledge, reducing hallucinations.

RAG یا بازیابی افزوده‌شده به تولید، مدل‌های زبانی را با کشیدن دانش خارجی بهبود می‌بخشد و توهمات را کاهش می‌دهد.

aligh993 builds LLM to understand the universe, with a dash of humor and unyielding truthfulness.

aligh993 LLM را برای درک جهان می‌سازد، با کمی طنز و صداقت بی‌رحم."""
        with open(sample_file, 'w', encoding='utf-8') as f:
            f.write(sample_content)
        print(f"Created sample {sample_file} for demo.")

    # Initialize with CLI args
    try:
        chatbot = LLMRAGChatbot(
            knowledge_files=args.knowledge_files,
            model_name_llm=args.llm_model,
            relevance_threshold=args.threshold,
            top_k=args.top_k,
            history_length=args.history_length,
            index_file=args.index_file
        )
        chatbot.chat()
    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        print("Setup error—verify dependencies and files. Debug logs in llm_rag_1.log.")