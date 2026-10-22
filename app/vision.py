import io
import json
from PIL import Image
from ollama import Client

from config import OLLAMA_URL, OLLAMA_TIMEOUT, VISION_MODEL, CATEGORIAS_RESIDUOS

client = Client(host=OLLAMA_URL, timeout=OLLAMA_TIMEOUT)

# Imagens menores = inferência local bem mais rápida e menos memória.
MAX_DIMENSAO = 896
QUALIDADE_JPEG = 85

CLASSIFICATION_PROMPT = f"""
Você é um classificador especializado em resíduos sólidos. Analise a imagem enviada e identifique
o objeto principal descartado.

Categorias permitidas: {", ".join(CATEGORIAS_RESIDUOS)}

Responda ESTRITAMENTE em formato JSON com as seguintes chaves:
{{
  "objeto": "nome curto do objeto",
  "categoria": "uma das categorias da lista",
  "confianca": "alta | media | baixa",
  "observacoes": "detalhes como sujeira, avarias ou materiais mistos",
  "materiais_mistos": true ou false
}}
"""


def _redimensionar_imagem(image_bytes: bytes) -> bytes:
    """Reduz a imagem (lado maior <= MAX_DIMENSAO) e recomprime como JPEG."""
    try:
        imagem = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        largura, altura = imagem.size
        maior_lado = max(largura, altura)
        if maior_lado > MAX_DIMENSAO:
            escala = MAX_DIMENSAO / maior_lado
            imagem = imagem.resize(
                (int(largura * escala), int(altura * escala)), Image.LANCZOS
            )

        buffer = io.BytesIO()
        imagem.save(buffer, format="JPEG", quality=QUALIDADE_JPEG, optimize=True)
        return buffer.getvalue()
    except Exception:
        return image_bytes


def classify_image(image_bytes: bytes, media_type: str = "image/jpeg") -> dict:
    """Recebe os bytes de uma imagem e retorna a classificação estruturada."""
    image_bytes = _redimensionar_imagem(image_bytes)

    try:
        response = client.chat(
            model=VISION_MODEL,
            format="json",
            options={"temperature": 0, "num_predict": 500},
            messages=[
                {
                    "role": "user",
                    "content": CLASSIFICATION_PROMPT,
                    "images": [image_bytes],
                }
            ],
        )

        raw_text = response["message"]["content"].strip()
        return json.loads(raw_text)

    except Exception as e:
        return {
            "objeto": "desconhecido",
            "categoria": "rejeito (não reciclável)",
            "confianca": "baixa",
            "observacoes": f"Erro na análise de imagem: {str(e)}",
            "materiais_mistos": False,
        }