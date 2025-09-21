import os
from pathlib import Path
from fpdf import FPDF


def create_pdf(path: Path, title: str, paragraphs: list[str]):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=16)
    pdf.cell(0, 10, title, ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", size=12)
    for p in paragraphs:
        pdf.multi_cell(0, 8, p)
        pdf.ln(2)
    pdf.output(str(path))


def main():
    base_dir = Path(__file__).resolve().parents[1] / "documentos"
    os.makedirs(base_dir, exist_ok=True)

    file1 = base_dir / "guia_rag.pdf"
    file2 = base_dir / "manual_chatbot.pdf"

    create_pdf(
        file1,
        "Guia Rápido de RAG",
        [
            "RAG (Retrieval-Augmented Generation) combina recuperação de contexto com modelos de linguagem para produzir respostas fundamentadas.",
            "O pipeline típico envolve: ingestão de documentos, chunking, embeddings, indexação (FAISS) e recuperação via similaridade.",
            "Benefícios: respostas mais precisas e citáveis, redução de alucinações e atualização de conhecimento sem re-treinar o modelo.",
        ],
    )

    create_pdf(
        file2,
        "Manual do Chatbot",
        [
            "Este chatbot usa modelos locais via Ollama (por exemplo, llama3.2:3b) e embeddings nomic-embed-text.",
            "Para iniciar, instale dependências, rode a ingestão dos PDFs e inicie o chat.",
            "Use perguntas claras. Se a resposta não estiver nos documentos, o bot informará que não encontrou.",
        ],
    )

    print(f"Criados: {file1}\nCriados: {file2}")


if __name__ == "__main__":
    main()


