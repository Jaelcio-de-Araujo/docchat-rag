# 📄 DocChat RAG

Sistema de **RAG (Retrieval-Augmented Generation)** simples, modular e funcional para consulta e chat sobre documentos (PDF e TXT) utilizando o modelo **Gemini 3.1 Flash Lite** do Google.

---

## ⚡ Como o Sistema Funciona

O fluxo do sistema é dividido em **4 etapas diretas**:

```
[Documento PDF/TXT] 
       │
       ▼
 1. Ingestão & Chunking ──► Extrai o texto e divide em blocos com sobreposição (`rag/chunker.py`)
       │
       ▼
 2. Embeddings Locais    ──► Converte cada bloco em vetores semânticos via `all-MiniLM-L6-v2` (`rag/embeddings.py`)
       │
       ▼
 3. Busca Vetorial (FAISS) ──► Encontra os trechos mais relevantes para a pergunta do usuário (`rag/retriever.py`)
       │
       ▼
 4. Geração com Gemini   ──► Envia o contexto recuperado + pergunta para o `gemini-3.1-flash-lite` (`rag/generator.py`)
       │
       ▼
[Resposta Fundamentada + Fontes]
```

---

## 📁 Estrutura do Projeto

```text
docchat-rag/
├── app.py                  # Interface web interativa (Streamlit)
├── requirements.txt        # Dependências do projeto
├── .env.example            # Exemplo de configuração de variáveis de ambiente
├── data/                   # Diretório para armazenamento de dados/documentos
├── tests/
│   └── test_rag_pipeline.py# Testes unitários do pipeline RAG
└── rag/
    ├── __init__.py         # Exportação dos módulos principais
    ├── document_loader.py  # Leitura e extração de PDF e TXT
    ├── chunker.py          # Divisão de texto em blocos configuráveis
    ├── embeddings.py       # Vetorização local (Sentence Transformers)
    ├── vector_store.py     # Banco vetorial em memória (FAISS)
    ├── retriever.py        # Recuperação dos K trechos mais similares
    └── generator.py        # Geração de resposta via SDK google-genai
```

---

## 🚀 Como Executar

### 1. Configurar variáveis de ambiente
Copie o arquivo `.env.example` para `.env` e insira sua chave da API Gemini:
```bash
cp .env.example .env
```
No arquivo `.env`:
```env
GEMINI_API_KEY=sua_chave_do_google_ai_studio
GEMINI_MODEL=gemini-3.1-flash-lite
```

### 2. Instalar dependências
```bash
pip install -r requirements.txt
```

### 3. Iniciar a aplicação
```bash
streamlit run app.py
```

### 4. Executar os testes
```bash
python -m unittest discover tests
```

