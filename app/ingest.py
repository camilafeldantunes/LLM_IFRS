import os
import glob
from haystack import Pipeline, Document
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.embedders.ollama import OllamaDocumentEmbedder
from haystack_integrations.document_stores.chroma import ChromaDocumentStore

from config import (
    OLLAMA_URL,
    OLLAMA_TIMEOUT,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)

DOCS_DIR = "data/docs"


def indexar():
    print("Iniciando ingestão com Haystack 2.x + Ollama...")

    document_store = ChromaDocumentStore(
        persist_path=CHROMA_DIR,
        collection_name=COLLECTION_NAME
    )

    arquivos = glob.glob(os.path.join(DOCS_DIR, "**/*.txt"), recursive=True) + \
               glob.glob(os.path.join(DOCS_DIR, "**/*.md"), recursive=True)

    if not arquivos:
        print("Nenhum arquivo .txt ou .md encontrado em data/docs.")
        return

    documentos = []
    for caminho in arquivos:
        with open(caminho, "r", encoding="utf-8") as f:
            documentos.append(
                Document(content=f.read(), meta={"fonte": os.path.basename(caminho)})
            )

    indexing_pipeline = Pipeline()
    indexing_pipeline.add_component(
        "splitter", DocumentSplitter(split_by="word", split_length=200, split_overlap=30)
    )
    indexing_pipeline.add_component(
        "embedder",
        OllamaDocumentEmbedder(
            model=EMBEDDING_MODEL,
            url=OLLAMA_URL,
            timeout=OLLAMA_TIMEOUT,
        )
    )
    indexing_pipeline.add_component(
        "writer",
        DocumentWriter(document_store=document_store, policy=DuplicatePolicy.OVERWRITE)
    )

    indexing_pipeline.connect("splitter.documents", "embedder.documents")
    indexing_pipeline.connect("embedder.documents", "writer.documents")

    indexing_pipeline.run({"splitter": {"documents": documentos}})
    print("Indexação concluída com sucesso!")


if __name__ == "__main__":
    indexar()