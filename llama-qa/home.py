import streamlit as st
from pypdf import PdfReader
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.llms.openai import OpenAI

index = st.session_state.get("index")


def on_change_file():
    if "index" in st.session_state:
        st.session_state.pop("index")


st.title("Q&A")

# PDFをアップロードする
pdf_file = st.file_uploader("PDFをアップロードしてください", type="pdf", on_change=on_change_file)

if pdf_file:
    with st.spinner(text="準備中..."):
        reader = PdfReader(pdf_file)
        documents = [
            Document(text=page.extract_text(), metadata={"page_label": label})
            for page, label in zip(reader.pages, reader.page_labels)
        ]

        Settings.llm = OpenAI(model="gpt-3.5-turbo", temperature=0)
        index = VectorStoreIndex.from_documents(documents=documents)

if index is not None:
    user_message = st.text_input(label="質問を入力してください")

    if user_message:
        with st.spinner(text="検索中..."):
            query_engine = index.as_query_engine()
            results = query_engine.query(user_message)
            st.write(results.response)
