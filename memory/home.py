import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import MessagesPlaceholder, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.globals import set_debug, set_verbose

set_verbose(True) # フォーマットされたプロンプトなどが表示される
set_debug(True)   # LangChainの挙動が最も詳細に出力される

st.title("OpenAI Chat")

system_prompt = """
あなたはAIエージェントです。
"""

def create_chain():
    chat = ChatOpenAI(
        model="gpt-3.5-turbo",
    )
    # プロンプトに会話履歴(history)を差し込むための設定
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("user", "{input}"),
        ]
    )

    # 会話履歴はst.session_state.messagesで保持し、呼び出し時にhistoryとして渡す
    return prompt | chat | StrOutputParser()

# 一度だけ初期化。セッションで保持しないと毎回初期化されてしまう
if "chain" not in st.session_state:
    st.session_state.chain = create_chain()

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
    history = [(m["role"], m["content"]) for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})

    # チャットの実行
    response = st.session_state.chain.invoke({"history": history, "input": prompt})
    with st.chat_message("system"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})

