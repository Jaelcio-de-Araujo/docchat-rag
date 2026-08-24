import os
import streamlit as st
from dotenv import load_dotenv

from rag import (
    EmbeddingModel,
    Generator,
    Retriever,
    VectorStore,
    load_document,
    split_text,
)

load_dotenv()

st.set_page_config(page_title="DocChat RAG", page_icon="📄", layout="wide")


@st.cache_resource
def get_embedding_model():
    """Carrega o modelo de embedding uma única vez em memória."""
    return EmbeddingModel()


def initialize_session_state():
    """Inicializa as variáveis de estado da sessão do Streamlit."""
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "indexed_file" not in st.session_state:
        st.session_state.indexed_file = None
    if "total_chunks" not in st.session_state:
        st.session_state.total_chunks = 0


def process_uploaded_file(uploaded_file, embedding_model):
    """Extrai texto, quebra em chunks e indexa no VectorStore."""
    with st.spinner("Processando e indexando documento..."):
        text = load_document(uploaded_file, filename=uploaded_file.name)
        if not text.strip():
            st.error("Não foi possível extrair texto do documento.")
            return

        chunks = split_text(text, chunk_size=800, overlap=100)
        if not chunks:
            st.error("Nenhum trecho de texto gerado.")
            return

        embeddings = embedding_model.encode(chunks)

        st.session_state.vector_store.clear()
        st.session_state.vector_store.add_texts(chunks, embeddings)
        st.session_state.indexed_file = uploaded_file.name
        st.session_state.total_chunks = len(chunks)
        st.success(f"Documento indexado com sucesso! ({len(chunks)} chunks gerados)")


def main():
    initialize_session_state()
    embedding_model = get_embedding_model()

    # Barra lateral de configurações
    with st.sidebar:
        st.header("⚙️ Configurações")

        env_api_key = os.getenv("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "Gemini API Key",
            value=env_api_key,
            type="password",
            help="Sua chave de API do Google Gemini (ou configure em .env)",
        )

        model_name = st.selectbox(
            "Modelo Gemini",
            options=["gemini-3.1-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"],
            index=0,
            help="Modelo LLM utilizado para gerar as respostas.",
        )

        st.divider()
        st.header("📁 Documento")
        uploaded_file = st.file_uploader("Envie um arquivo PDF ou TXT", type=["pdf", "txt"])

        if uploaded_file is not None:
            if st.session_state.indexed_file != uploaded_file.name:
                process_uploaded_file(uploaded_file, embedding_model)

        if st.session_state.indexed_file:
            st.info(f"📄 **Arquivo ativo:** {st.session_state.indexed_file}\n\n🔢 **Chunks:** {st.session_state.total_chunks}")
            if st.button("Limpar Documento"):
                st.session_state.vector_store.clear()
                st.session_state.indexed_file = None
                st.session_state.total_chunks = 0
                st.session_state.messages = []
                st.rerun()

    # Área principal do Chat
    st.title("📄 DocChat - RAG com Gemini")
    st.caption("Faça perguntas sobre os seus documentos de forma rápida e precisa.")

    # Exibe o histórico de mensagens
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("🔍 Trechos consultados"):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(f"**Trecho {i}:**\n{src}")

    # Entrada do usuário
    if prompt := st.chat_input("Digite sua pergunta sobre o documento..."):
        if not api_key:
            st.warning("⚠️ Por favor, insira sua GEMINI_API_KEY na barra lateral ou no arquivo .env.")
            return

        if len(st.session_state.vector_store) == 0:
            st.warning("⚠️ Envie um documento primeiro para realizar perguntas.")
            return

        # Registra pergunta do usuário
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Processa recuperação e geração
        with st.chat_message("assistant"):
            with st.spinner("Buscando no documento e gerando resposta..."):
                retriever = Retriever(st.session_state.vector_store, embedding_model, top_k=4)
                context_chunks = retriever.retrieve(prompt)

                try:
                    generator = Generator(api_key=api_key, model_name=model_name)
                    response_text = generator.generate_answer(prompt, context_chunks)
                except Exception as e:
                    response_text = f"Erro na geração: {str(e)}"

                st.markdown(response_text)

                if context_chunks:
                    with st.expander("🔍 Trechos consultados"):
                        for i, src in enumerate(context_chunks, 1):
                            st.markdown(f"**Trecho {i}:**\n{src}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text,
                    "sources": context_chunks,
                })


if __name__ == "__main__":
    main()