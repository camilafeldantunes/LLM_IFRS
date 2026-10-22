import os
from dotenv import load_dotenv

load_dotenv()

# --- Ollama (local) ---
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "180"))  # modelos locais podem demorar

VISION_MODEL = os.getenv("VISION_MODEL", "gemma3:4b")        # precisa suportar imagens
TEXT_MODEL = os.getenv("TEXT_MODEL", "llama3.1:8b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")     # multilíngue (bom p/ português)

CHROMA_DIR = os.getenv("CHROMA_DIR", "data/chroma")
# Nome novo de propósito: os vetores do OpenAI têm outra dimensão e não
# podem conviver na mesma coleção com os do Ollama.
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "residuos_conhecimento_ollama")

TOP_K = int(os.getenv("TOP_K", "4"))

CATEGORIAS_RESIDUOS = [
    "papel/papelão", "plástico", "vidro", "metal",
    "orgânico", "eletrônico (e-lixo)", "pilha/bateria",
    "perigoso/químico", "rejeito (não reciclável)"
]