import streamlit as st
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.globals import set_debug, set_verbose

set_verbose(True) # フォーマットされたプロンプトなどが表示される
set_debug(True)   # LangChainの挙動が最も詳細に出力される

st.title("OpenAI Chat")

system_prompt = """
あなたはAIエージェントです。
"""

@tool("duckduckgo-search")
def duckduckgo_search(query: str) -> str:
    """最新の情報を取得したい時に使うWeb検索ツールです。"""
    try:
        results = DDGS().text(query, max_results=5)
    except DDGSException as e:
        return f"検索結果を取得できませんでした: {e}"
    return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results)


def build_agent():
    chat = ChatOpenAI(
        model="gpt-3.5-turbo",
    )
    return create_agent(
        model=chat,
        tools=[duckduckgo_search],
        system_prompt=system_prompt,
    )

# 一度だけ初期化。セッションで保持しないと毎回初期化されてしまう
if "agent" not in st.session_state:
    st.session_state.agent = build_agent()

# 会話履歴の初期化
if "messages" not in st.session_state:
    st.session_state.messages = []

# 保持されている会話履歴を表示
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Message to chatbot"):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # チャットの実行。会話履歴をすべてmessagesとして渡す
    response = st.session_state.agent.invoke({"messages": st.session_state.messages})
    output = response["messages"][-1].content  # 最後のメッセージがエージェントの最終回答
    with st.chat_message("system"):
        st.markdown(output)
    st.session_state.messages.append({"role": "assistant", "content": output})

