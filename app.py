"""声海问答 · Streamlit 版（用于云端部署）

本地运行：
    streamlit run app.py

云端部署：
    1. 推到 GitHub（public 仓库）
    2. share.streamlit.io 新建应用，指向 app.py
    3. Settings → Secrets 里填 OPENAI_API_KEY 等
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from openai import OpenAI

from prompt import SYSTEM_PROMPT_V2
from retriever import KnowledgeBase

BASE_DIR = Path(__file__).parent
MAX_HISTORY = 8  # 保留最近 8 轮


# ---------------------------------------------------------------- 配置读取
def secret(name: str, default: str = "") -> str:
    """优先读 Streamlit secrets，其次读环境变量。"""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


API_KEY = secret("OPENAI_API_KEY")
BASE_URL = secret("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
MODEL = secret("MODEL", "deepseek-chat")
TEMPERATURE = float(secret("TEMPERATURE", "0.3"))


@st.cache_resource(show_spinner=False)
def load_kb() -> KnowledgeBase:
    return KnowledgeBase(BASE_DIR / "data", min_score=0.25, top_k=3)


@st.cache_resource(show_spinner=False)
def get_client() -> OpenAI:
    return OpenAI(api_key=API_KEY, base_url=BASE_URL)


KB = load_kb()


# ---------------------------------------------------------------- 核心逻辑
def build_context(hits: list[dict]) -> str:
    if not hits:
        return "【检索到的知识库片段】\n（无。知识库未命中任何相关片段。）"
    blocks = []
    for i, hit in enumerate(hits, start=1):
        blocks.append(
            f"[片段{i}] 相关度 {hit['score']}\n"
            f"术语：{hit['zh']} / {hit['en'] or '—'} / {hit['abbr'] or '—'}\n"
            f"定义：{hit['desc'] or '（该条目定义尚未录入）'}\n"
            f"出处：{hit['source'] or f'知识库片段{i}'}"
        )
    return "【检索到的知识库片段】\n" + "\n\n".join(blocks)


def answer(text: str) -> tuple[str, list[dict]]:
    hits = KB.search(text)
    messages = [{"role": "system", "content": SYSTEM_PROMPT_V2}]
    messages += [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.history[-MAX_HISTORY * 2 :]
    ]
    messages.append(
        {"role": "user", "content": f"{build_context(hits)}\n\n【用户问题】\n{text}"}
    )
    resp = get_client().chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=1200,
    )
    return resp.choices[0].message.content or "", hits


# ---------------------------------------------------------------- 页面
st.set_page_config(page_title="声海问答", page_icon="🐋", layout="centered")

st.title("🐋 声海问答")
st.caption("水声与海洋声学术语科普智能体 · 定义可溯源")

if "history" not in st.session_state:
    st.session_state.history = []  # [{"role","content","sources"}]
if "turns" not in st.session_state:
    st.session_state.turns = 0

with st.sidebar:
    st.markdown("### 关于")
    st.markdown(
        "面向刚接触水声与海洋声学的学生，回答术语的**中英文全称、缩写、定义与出处**，"
        "并辨析易混概念。"
    )
    st.divider()
    st.metric("知识库条目", len(KB))
    st.caption(f"模型：`{MODEL}`　温度：`{TEMPERATURE}`")
    st.divider()
    if st.button("清空对话", use_container_width=True):
        st.session_state.history = []
        st.session_state.turns = 0
        st.rerun()
    st.divider()
    st.caption("试试这些问题：")
    for q in ["传播损失是什么？", "水声和声呐有什么区别？", "什么是会聚区？"]:
        st.caption(f"· {q}")

if not API_KEY:
    st.error(
        "未配置 OPENAI_API_KEY。本地请在 `.streamlit/secrets.toml` 或环境变量中填写；"
        "云端请在 Settings → Secrets 中填写。"
    )

# 欢迎语
if not st.session_state.history:
    with st.chat_message("assistant"):
        st.markdown(
            "你好，我是**声海问答**。可以问我水声与海洋声学的中英文术语，"
            "例如「传播损失是什么」「水声和声呐有什么区别」。\n\n"
            "遇到知识库未收录的词，我会直说不知道，不会编。"
        )

# 历史消息
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("检索命中：" + "；".join(msg["sources"]))

# 输入
if prompt := st.chat_input("输入问题，回车发送…"):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("检索知识库并生成回答…"):
            try:
                text, hits = answer(prompt)
            except Exception as exc:  # 网络或密钥问题
                st.error(f"调用失败：{exc}")
                st.stop()
        st.markdown(text)
        sources = [
            f"{h['zh']}（{h['en'] or '—'}）· 相关度 {h['score']}" for h in hits
        ]
        if sources:
            st.caption("检索命中：" + "；".join(sources))
        elif hits == []:
            st.caption("检索命中：无（知识库未收录）")

    st.session_state.history.append(
        {"role": "assistant", "content": text, "sources": sources}
    )
    st.session_state.turns += 1
    # 只保留最近 8 轮用于上下文
    st.session_state.history = st.session_state.history[-(MAX_HISTORY * 2) :]

st.divider()
st.caption(
    "© 2026 【262212288515 崔兆钦】 · 课程作业演示 · "
    f"知识库 {len(KB)} 条 · 回答仅供学习参考，专业结论请以教材原文为准"
)
