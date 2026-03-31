import requests
import json
import os
from datetime import datetime
from dotenv import load_dotenv
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
api_key = os.getenv("ZHIPU_API_KEY")
url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}

# ========== 1. 加载知识库并初始化 Chroma ==========
def load_knowledge_base():
    with open("knowledge.txt", "r", encoding="utf-8") as f:
        text = f.read()
    
    # 动态分块：根据平均句子长度调整 chunk_size
    sentences = text.split("。")
    avg_len = sum(len(s) for s in sentences) / len(sentences) if sentences else 0
    if avg_len < 50:
        chunk_size = 300
    elif avg_len < 150:
        chunk_size = 500
    else:
        chunk_size = 800
    chunk_overlap = int(chunk_size * 0.1)
    
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "!", "?", ";", ",", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    
    # 初始化 Chroma
    client = chromadb.PersistentClient(path="./chroma_data")
    collection = client.get_or_create_collection(name="my_knowledge")
    
    if collection.count() == 0:
        print(f"正在生成知识库向量（使用 embedding-3)...")
        embed_url = "https://open.bigmodel.cn/api/paas/v4/embeddings"
        def get_embedding(t):
            data = {"model": "embedding-3", "input": t}
            resp = requests.post(embed_url, headers=headers, json=data)
            return resp.json()["data"][0]["embedding"]
        
        for i, chunk in enumerate(chunks):
            emb = get_embedding(chunk)
            collection.add(
                ids=[str(i)],
                embeddings=[emb],
                documents=[chunk]
            )
        print("知识库向量化完成")
    return collection
# ========== 2. RAG 检索函数 ==========
def search_knowledge(question):
    
    # 将问题向量化（同样使用 embedding-3）
    global knowledge_collection
    embed_url = "https://open.bigmodel.cn/api/paas/v4/embeddings"
    data = {"model": "embedding-3", "input": question}
    resp = requests.post(embed_url, headers=headers, json=data)
    q_emb = resp.json()["data"][0]["embedding"]
    
    # 检索 top-3 片段
    results = knowledge_collection.query(
        query_embeddings=[q_emb],
        n_results=3
    )
    if results['documents'] and results['documents'][0]:
        docs = results['documents'][0]
        combined = "\n\n".join(docs)
        return combined
    else:
        return "未找到相关信息"
# ========== 3. 定义工具 ==========
def get_current_time():
    return datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")

# 工具描述（给模型看）
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "在私有知识库中搜索相关信息。当用户询问关于个人知识、文档内容、特定信息时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "用户的问题"
                    }
                },
                "required": ["question"]
            }
        }
    }
]

# ========== 4. 主循环 ==========
messages = [
    {"role": "system", "content": "你是一个助手，可以调用工具。当用户询问私有知识时，使用 search_knowledge 工具；询问时间时，使用 get_current_time。根据工具结果回答用户。"}
]

print("全能助手已启动（支持知识库检索+时间查询），输入 quit 退出")
while True:
    user_input = input("你: ")
    if user_input.lower() == "quit":
        break
    messages.append({"role": "user", "content": user_input})
    
    # 第一次请求
    data = {
        "model": "glm-4-flash",
        "messages": messages,
        "tools": tools
    }
    resp = requests.post(url, headers=headers, json=data)
    result = resp.json()
    choice = result["choices"][0]
    message = choice["message"]
    
    if "tool_calls" in message and message["tool_calls"]:
        # 处理工具调用（这里假设一次只调用一个工具）
        tool_call = message["tool_calls"][0]
        tool_name = tool_call["function"]["name"]
        args = json.loads(tool_call["function"]["arguments"])
        
        if tool_name == "get_current_time":
            tool_result = get_current_time()
        elif tool_name == "search_knowledge":
            tool_result = search_knowledge(args["question"])
        else:
            tool_result = "未知工具"
        
        # 将模型的工具调用请求加入历史
        messages.append(message)
        # 将工具结果加入历史
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
       "content": tool_result
        })
        
        # 第二次请求，生成最终回答
        data2 = {
            "model": "glm-4-flash",
            "messages": messages
        }
        resp2 = requests.post(url, headers=headers, json=data2)
        final_result = resp2.json()
        final_message = final_result["choices"][0]["message"]
        reply = final_message["content"]
        print("AI:", reply)
        messages.append({"role": "assistant", "content": reply})
    else:
        # 直接回答
        reply = message["content"]
        print("AI:", reply)
        messages.append({"role": "assistant", "content": reply})