# @author: ALI GHANBARI 
# @email: alighanbari446@gmail.com

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. بارگذاری مدل فارسی از HuggingFace
model = SentenceTransformer('HooshvareLab/bert-fa-base-uncased-sentiment-digikala')  # مدل فارسی

# Use a pipeline as a high-level helper
# from transformers import pipeline

# model = pipeline("text-classification", model="HooshvareLab/bert-fa-base-uncased-sentiment-digikala")

# 2. بارگذاری متن‌ها و تکه‌تکه کردن آن‌ها
def load_documents(path):
    with open(path, encoding="utf-8") as f:
        content = f.read()
    docs = [p.strip() for p in content.split('\n') if p.strip()]
    return docs

documents = load_documents("fa_articles.txt")

# 3. تولید embedding برای اسناد
doc_embeddings = model.encode(documents)

# 4. ساخت ایندکس FAISS
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings))

# 5. سوال کاربر
query = "FAISS چیست و در چه کاربردی استفاده می‌شود؟"
query_embedding = model.encode([query])

# 6. جستجو در FAISS
k = 2
_, top_indices = index.search(np.array(query_embedding), k)

# 7. استخراج اسناد مرتبط
retrieved_docs = [documents[i] for i in top_indices[0]]

# 8. پاسخ‌گویی ساده با خلاصه‌سازی rule-based
print("اسناد مرتبط:")
for doc in retrieved_docs:
    print("→", doc)

# 9. تولید پاسخ ترکیبی
answer = "\n".join(retrieved_docs)
print("\n🔍 پاسخ نهایی:")
print(answer)
