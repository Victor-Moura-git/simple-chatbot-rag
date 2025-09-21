import argparse
import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, BSHTMLLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS


SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".md"}


def collect_files(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    files: List[Path] = []
    for ext in SUPPORTED_EXTENSIONS:
        files.extend(path.rglob(f"*{ext}"))
    return files


def load_documents(file_paths: List[Path]):
    documents = []
    for file_path in file_paths:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif suffix in {".html", ".htm"}:
            loader = BSHTMLLoader(str(file_path), open_encoding="utf-8")
        elif suffix == ".md":
            loader = TextLoader(str(file_path), encoding="utf-8")
        else:
            # Should not reach here due to filter, but guard anyway
            continue
        docs = loader.load()
        for d in docs:
            # Track the source path for attribution
            d.metadata = d.metadata or {}
            d.metadata["source"] = str(file_path)
        documents.extend(docs)
    return documents


def build_vectorstore(docs, index_dir: Path):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        add_start_index=True,
    )
    splits = text_splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vs = FAISS.from_documents(splits, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(index_dir))


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Ingest documents and build FAISS index")
    parser.add_argument("--path", required=True, help="Path to a folder or a single file")
    parser.add_argument(
        "--out",
        default=None,
        help="Directory to save the FAISS index (default: storage/faiss_index)",
    )
    args = parser.parse_args()

    data_path = Path(os.path.abspath(args.path))
    if not data_path.exists():
        raise FileNotFoundError(f"Caminho não encontrado: {data_path}")

    index_dir = (
        Path(os.path.abspath(args.out))
        if args.out
        else Path(os.path.abspath(Path(__file__).parent / "storage/faiss_index"))
    )

    files = collect_files(data_path)
    if not files:
        raise ValueError(
            f"Nenhum arquivo suportado encontrado em {data_path}. Extensões: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    print(f"Encontrados {len(files)} arquivos. Carregando e dividindo...")
    docs = load_documents(files)
    print(f"Documentos carregados: {len(docs)}. Construindo índice...")
    build_vectorstore(docs, index_dir)
    print(f"Índice salvo em: {index_dir}")


if __name__ == "__main__":
    main()


