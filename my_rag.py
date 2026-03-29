import requests
import json
import numpy as np  # 用于向量计算（需安装：pip install numpy）
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("ZHIPU_API_KEY")

# ========== 1. 加载知识库 ==========
with open("knowledge.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 简单分块：按句号分割（实际应用中会用更智能的方式）
chunks = text.split("。")
# 去掉空字符串
chunks = [chunk.strip() for chunk in chunks if chunk.strip()]

print("知识库已分成", len(chunks), "个片段：")
for i, chunk in enumerate(chunks):
    print(f"{i+1}. {chunk}")

# ========== 2. 将每个片段变成向量（Embedding） ==========
# 智谱 Embedding API 地址
embed_url = "https://open.bigmodel.cn/api/paas/v4/embeddings"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}

def get_embedding(text):
    """调用智谱 embedding 接口，返回向量列表"""
    data = {
        "model": "embedding-2",  # 智谱的 embedding 模型
        "input": text
    }
    resp = requests.post(embed_url, headers=headers, json=data)
    if resp.status_code != 200:
        print("Embedding 请求失败:", resp.text)
        return None
    result = resp.json()
    return result["data"][0]["embedding"]

# 为每个片段生成向量
chunk_embeddings = []
for chunk in chunks:
    emb = get_embedding(chunk)
    if emb:
        chunk_embeddings.append(emb)
    else:
        # 如果失败，补一个全零向量，避免索引错位
        chunk_embeddings.append([0.0] * 1024)  # 智谱 embedding-2 维度是1024

print("\n已为所有片段生成向量")

# ========== 3. 用户提问 ==========
question = input("\n请输入你的问题: ")

# 将问题也变成向量
question_emb = get_embedding(question)
if not question_emb:
    print("问题向量化失败")
    exit()

# ========== 4. 计算相似度，找出最相关的片段 ==========
# 用余弦相似度（dot product 即可，因为 embedding 已归一化）
similarities = []
for emb in chunk_embeddings:
    sim = np.dot(question_emb, emb)  # 点积
    similarities.append(sim)

# 找到相似度最高的片段（这里取 top1）
best_idx = np.argmax(similarities)
best_chunk = chunks[best_idx]
best_score = similarities[best_idx]

print(f"\n最相关的片段(相似度 {best_score:.4f}):\n{best_chunk}")

# ========== 5. 构建提示词，让模型根据片段回答 ==========
prompt = f"""根据以下信息回答问题。如果信息中没有提到答案，就说不知道。

信息：
{best_chunk}

问题：{question}
"""

# 调用对话模型
chat_url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
data = {
    "model": "glm-4-flash",
    "messages": [
        {"role": "user", "content": prompt}
    ]
}
resp = requests.post(chat_url, headers=headers, json=data)
result = resp.json()
answer = result["choices"][0]["message"]["content"]

print("\nAI 回答：", answer)