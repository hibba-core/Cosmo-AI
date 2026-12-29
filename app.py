"""Streamlit frontend for Cosmo AI, an astronomy RAG chatbot."""

import streamlit as st
from rag import get_retriever, create_qa_chain, answer_question

st.set_page_config(page_title="Cosmo AI", page_icon="🚀", layout="centered")
st.title("🚀 Cosmo AI")
st.write("Explore planets, stars, galaxies, black holes, space missions and the universe.")


@st.cache_resource
def initialize_rag():
    return get_retriever(), create_qa_chain()


try:
    with st.spinner("Loading the astronomy knowledge base..."):
        retriever, chain = initialize_rag()
except Exception as exc:
    st.error(
        f"Initialization failed ({type(exc).__name__}). "
        "Check your dependencies, data folder, .env settings and internet connection."
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about astronomy or space...")

if question and question.strip():
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the astronomy knowledge base..."):
                answer = answer_question(question, retriever, chain)
        except Exception as exc:
            answer = (
                f"Unable to generate an answer ({type(exc).__name__}). "
                "Check API access, quota and internet connection."
            )

        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
