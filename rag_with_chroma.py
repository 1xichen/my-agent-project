import requests
import json
import os
import chromadb
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("ZHIPU_API_KEY")

# ========== 1. 初始化 Chroma 客户端 ==========
# 使用本地持久化存储，数据会保存在 ./chroma_data 文件夹中
client = chromadb.PersistentClient(path="./chroma_data")

# 创建一个集合（Collection），相当于一张表
# get_or_create_collection 避免重复创建
collection = client.get_or_create_collection(name="my_knowledge")

# ========== 2. 加载知识库 ==========
with open("knowledge.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 简单分块：按句号分割
chunks = text.split("。")
chunks = [chunk.strip() for chunk in chunks if chunk.strip()]

print("知识库已分成", len(chunks), "个片段：")
for i, chunk in enumerate(chunks):
    print(f"{i+1}. {chunk}")

# ========== 3. 为每个片段生成向量并存入 Chroma ==========
# 智谱 Embedding API 地址
embed_url = "https://open.bigmodel.cn/api/paas/v4/embeddings"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}

def get_embedding(text):
    """调用智谱 embedding 接口，返回向量列表"""
    data = {
        "model": "embedding-2",
        "input": text
    }
    resp = requests.post(embed_url, headers=headers, json=data)
    if resp.status_code != 200:
        print("Embedding 请求失败:", resp.text)
        return None
    result = resp.json()
    return result["data"][0]["embedding"]

# 检查是否已经有数据，避免重复添加（可简单根据集合中的文档数量判断）
if collection.count() == 0:
    print("\n正在为知识库生成向量并存入 Chroma...")
    for i, chunk in enumerate(chunks):
        emb = get_embedding(chunk)
        if emb:
            # Chroma 要求传入列表格式
            collection.add(
                ids=[str(i)],           # 每个片段的唯一 ID
                embeddings=[emb],       # 向量
                metadatas=[{"index": i}],  # 可选的元数据
                documents=[chunk]       # 原始文本
            )
            print(f"  已添加片段 {i+1}")
        else:
            print(f"  片段 {i+1} 向量化失败，跳过")
    print("知识库向量化完成")
else:
    print("\nChroma 中已有数据，跳过向量化步骤")

# ========== 4. 用户提问 ==========
question = input("\n请输入你的问题: ")

# 将问题也变成向量
question_emb = get_embedding(question)
if not question_emb:
    print("问题向量化失败")
    exit()

# ========== 5. 在 Chroma 中检索最相关的片段 ==========
# 调用 collection.query 方法，根据向量相似度检索
results = collection.query(
    query_embeddings=[question_emb],
    n_results=1          # 返回最相似的1个结果
)

# 提取结果
best_doc = results['documents'][0][0] if results['documents'] else None
best_score = results['distances'][0][0] if results['distances'] else None

if best_doc:
    print(f"\n最相关的片段(距离 {best_score:.4f}):\n{best_doc}")
else:
    print("\n未找到相关片段")
    best_doc = ""

# ========== 6. 构建提示词，让模型根据片段回答 ==========
if best_doc:
    prompt = f"""根据以下信息回答问题。如果信息中没有提到答案，就说不知道。

信息：
{best_doc}

问题：{question}
"""
else:
    prompt = question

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