import argparse
import subprocess
import sys
from pathlib import Path


def run_ingest(path: str):
    subprocess.run([sys.executable, str(Path(__file__).parent / "ingest.py"), "--path", path], check=True)


def run_chat():
    subprocess.run([sys.executable, str(Path(__file__).parent / "chat.py")], check=True)


def main():
    parser = argparse.ArgumentParser(description="RAG Chatbot - Orquestrador")
    parser.add_argument("--ingest", help="Caminho para pasta/arquivo a ser indexado", default=None)
    args = parser.parse_args()

    if args.ingest:
        run_ingest(args.ingest)
    run_chat()


if __name__ == "__main__":
    main()


