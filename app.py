
import streamlit as st
import requests
import json
import os
from datetime import datetime
from dotenv import load_dotenv
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 加载环境变量（API Key 仍从 .env 读取）
load_dotenv()
api_key = os.getenv("ZHIPU_API_KEY")
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}
url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
embed_url = "https://open.bigmodel.cn/api/paas/v4/embeddings"

# 注意：以下函数与之前相同，但为了避免重复，我直接复制优化后的版本
# 你也可以单独写一个模块，但这里为了方便演示，直接包含在 app.py 中

# ========== 1. 知识库加载（使用 Chroma 持久化） ==========
@st.cache_resource
def load_knowledge_base():
    with open("knowledge.txt", "r", encoding="utf-8") as f:
        text = f.read()
    
    # 动态分块（同优化后）
    sentences = text.split("。")
    avg_len = sum(len(s) for s in sentences) / len(sentences) if sentences else 0
    if avg_len < 50:
        chunk_size = 300
    elif avg_len < 150:
        chunk_size = 500
    else:
        chunk_size = 800
    chunk_overlap = int(chunk_size * 0.1)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    
    client = chromadb.PersistentClient(path="./chroma_data")
    collection = client.get_or_create_collection(name="my_knowledge")
    
    if collection.count() == 0:
        st.info("正在生成知识库向量（首次运行较慢，请稍等）...")
        def get_embedding(t):
            data = {"model": "embedding-2", "input": t}
            resp = requests.post(embed_url, headers=headers, json=data)
            return resp.json()["data"][0]["embedding"]
        for i, chunk in enumerate(chunks):
            emb = get_embedding(chunk)
            collection.add(ids=[str(i)], embeddings=[emb], documents=[chunk])
        st.success("知识库加载完成！")
    return collection
# ========== 2. RAG 检索函数 ==========
def search_knowledge(question, collection):
    data = {"model": "embedding-2", "input": question}
    resp = requests.post(embed_url, headers=headers, json=data)
    q_emb = resp.json()["data"][0]["embedding"]
    results = collection.query(query_embeddings=[q_emb], n_results=3)
    if results['documents'] and results['documents'][0]:
        docs = results['documents'][0]
        return "\n\n".join(docs)
    else:
        return "未找到相关信息"

# ========== 3. 工具定义 ==========
def get_current_time():
    return datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")

tools = [
    {
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": "在私有知识库中搜索与用户问题相关的信息。当用户询问关于特定人物（如小明）、个人数据、文档内容、内部资料等私有信息时，必须使用此工具。不要尝试自己回答这类问题。",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "用户提出的问题，例如：小明多大了？"
                }
            },
            "required": ["question"]
        }
    }
}
]

# ========== 4. 对话处理函数 ==========
def ask_assistant(messages, knowledge_collection):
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
        tool_call = message["tool_calls"][0]
        tool_name = tool_call["function"]["name"]
        args = json.loads(tool_call["function"]["arguments"])
        
        if tool_name == "get_current_time":
            tool_result = get_current_time()
        elif tool_name == "search_knowledge":
            tool_result = search_knowledge(args["question"], knowledge_collection)
        else:
            tool_result = "未知工具"
        
        messages.append(message)
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": tool_result
        })
              # 第二次请求
        data2 = {"model": "glm-4-flash", "messages": messages}
        resp2 = requests.post(url, headers=headers, json=data2)
        final_result = resp2.json()
        reply = final_result["choices"][0]["message"]["content"]
        messages.append({"role": "assistant", "content": reply})
        return reply
    else:
        reply = message["content"]
        messages.append({"role": "assistant", "content": reply})
        return reply

# ========== 5. Streamlit 界面 ==========
st.set_page_config(page_title="AI 全能助手", page_icon="🤖")
st.title("🤖 我的 AI 全能助手")

# 初始化聊天历史
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "你是一个智能助手。当用户询问任何关于个人信息、知识库内容、特定人物（如小明）的问题时，你必须使用 search_knowledge 工具从知识库中检索答案，绝对不要自己猜测或编造。只有在用户询问当前时间、天气等实时信息时，才使用 get_current_time 工具。如果用户问的是普通问题，可以直接回答。"}
    ]

# 加载知识库（使用缓存，避免重复加载）
knowledge_collection = load_knowledge_base()

# 显示聊天记录
for msg in st.session_state.messages:
    if "content" not in msg:
        continue   # 跳过没有 content 的消息（如工具调用中间消息）
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    elif msg["role"] == "assistant":
        with st.chat_message("assistant"):
            st.markdown(msg["content"])
# 用户输入
if prompt := st.chat_input("请输入你的问题"):
    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 调用助手并显示回复
    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            reply = ask_assistant(st.session_state.messages, knowledge_collection)
        st.markdown(reply)