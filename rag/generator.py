import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class Generator:
    """Gerador de respostas utilizando a API do Google Gemini."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
    ):
        resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        if not resolved_key or not str(resolved_key).strip():
            raise ValueError(
                "Chave de API do Gemini não configurada. Defina GEMINI_API_KEY no arquivo .env ou passe no construtor."
            )

        self.api_key = str(resolved_key).strip()
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
        self.client = genai.Client(api_key=self.api_key)

    def generate_answer(self, query: str, context_chunks: list[str]) -> str:
        """Gera resposta fundamentada nos trechos de contexto fornecidos."""
        if not context_chunks:
            return "Nenhum trecho relevante foi encontrado nos documentos carregados para responder a essa pergunta."

        formatted_context = "\n\n---\n\n".join(
            [f"[Trecho {i+1}]:\n{chunk}" for i, chunk in enumerate(context_chunks)]
        )

        prompt = f"""Você é um assistente especializado em responder perguntas com base estritamente nos documentos fornecidos.

Instruções:
- Responda à pergunta do usuário utilizando apenas as informações contidas no contexto abaixo.
- Seja claro, objetivo e preciso.
- Se a resposta não puder ser encontrada nas informações fornecidas, diga claramente: "Não encontrei essa informação nos documentos fornecidos."

---
Contexto:
{formatted_context}
---

Pergunta do Usuário: {query}
"""

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                ),
            )
            return response.text or "Não foi possível gerar uma resposta para esta consulta."
        except Exception as e:
            return f"Erro ao gerar resposta com o modelo {self.model_name}: {str(e)}"
