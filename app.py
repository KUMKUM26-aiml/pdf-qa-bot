import tempfile
import streamlit as st
from qa_engine import PDFQABot

st.set_page_config(page_title="PDF Q&A Bot", page_icon="📄")
st.title("📄 PDF Question Answering Bot")


@st.cache_resource
def load_bot():
    return PDFQABot()


bot = load_bot()

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded:
    if st.session_state.get("file_name") != uploaded.name:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            path = tmp.name
        with st.spinner("Reading your PDF..."):
            n = bot.load_pdf(path)
        st.session_state["file_name"] = uploaded.name
        st.success(f"Loaded {n} chunks from {uploaded.name}")

    question = st.text_input("Ask a question about your PDF")

    if question:
        with st.spinner("Thinking..."):
            answer, score = bot.answer(question)
            sources = bot.retrieve(question)
        st.subheader("Answer")
        st.write(answer)
        st.caption(f"Confidence: {score}")
        with st.expander("Show source passages"):
            for i, s in enumerate(sources, 1):
                st.markdown(f"**Passage {i}**")
                st.write(s)
else:
    st.info("Upload a PDF to get started.")