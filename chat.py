import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

from langchain_community.chat_models import ChatOllama
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


def load_vectorstore(index_dir: Path):
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vs = FAISS.load_local(
        str(index_dir), embeddings, allow_dangerous_deserialization=True
    )
    return vs


def build_chain(vs: FAISS):
    retriever = vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    llm = ChatOllama(model="llama3.2:3b", temperature=0)

    context_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Você é um assistente que reformula perguntas com base no histórico."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Você é um assistente que responde APENAS com base no CONTEXTO fornecido.\n"
                "REGRAS OBRIGATÓRIAS:\n"
                "1. Se o CONTEXTO estiver vazio, responda: 'Não encontrei essa informação nos documentos.'\n"
                "2. Se o CONTEXTO não contiver informações relacionadas à pergunta, responda: 'Não encontrei essa informação nos documentos.'\n"
                "3. NUNCA use conhecimento externo ou geral - apenas o que está no CONTEXTO\n"
                "4. Se tiver dúvida se a informação está no contexto, responda: 'Não encontrei essa informação nos documentos.'\n"
                "5. Cite sempre as fontes quando disponíveis no contexto\n"
                "\nCONTEXTO:\n{context}",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    history_aware_retriever = create_history_aware_retriever(
        llm=llm, retriever=retriever, prompt=context_prompt
    )

    combine_docs_chain = create_stuff_documents_chain(llm=llm, prompt=qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, combine_docs_chain)
    return rag_chain


def trim_history(history: List[BaseMessage], max_pairs: int = 3) -> List[BaseMessage]:
    # Keep last N pairs (Human+AI => 2 messages per pair)
    return history[-(max_pairs * 2) :]


def main():
    load_dotenv()
    index_dir = Path(os.path.abspath(Path(__file__).parent / "storage/faiss_index"))
    if not index_dir.exists():
        raise FileNotFoundError(
            f"Índice não encontrado em {index_dir}. Rode primeiro: python ingest.py --path /sua/pasta"
        )

    vs = load_vectorstore(index_dir)
    chain = build_chain(vs)

    chat_history: List[BaseMessage] = []
    print("Chat RAG iniciado. Use /exit para sair.")
    print("O chatbot agora é mais restritivo e responderá apenas com informações dos documentos.")
    print("Digite /debug para ativar/desativar modo debug que mostra quantos documentos foram encontrados.\n")
    
    debug_mode = False
    while True:
        try:
            user_input = input("Você: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nEncerrando...")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/exit", "sair", "quit", "q"}:
            print("Até mais!")
            break
        if user_input.lower() == "/debug":
            debug_mode = not debug_mode
            print(f"Modo debug {'ativado' if debug_mode else 'desativado'}.\n")
            continue

        # Primeiro, verificar manualmente a relevância dos documentos
        docs_with_scores = vs.similarity_search_with_score(user_input, k=4)
        
        # Filtrar documentos com score aceitável (menor é melhor no FAISS)
        relevant_docs = [doc for doc, score in docs_with_scores if score < 0.85]
        
        # Debug: mostrar quantos documentos foram encontrados
        if debug_mode:
            print(f"[DEBUG] Documentos total encontrados: {len(docs_with_scores)}")
            print(f"[DEBUG] Documentos relevantes (score < 0.85): {len(relevant_docs)}")
            if docs_with_scores:
                print(f"[DEBUG] Melhor score: {docs_with_scores[0][1]:.4f}")
                print(f"[DEBUG] Fonte: {docs_with_scores[0][0].metadata.get('source', 'N/A')}")
        
        if not relevant_docs:
            answer = "Não encontrei essa informação nos documentos."
        else:
            # Usar os documentos relevantes como contexto
            inputs = {"input": user_input, "chat_history": chat_history}
            result = chain.invoke(inputs)
            answer = result["answer"] if "answer" in result else result.get("output_text", "")
            
        print(f"Assistente: {answer}\n")

        # Update history and trim to last 3 pairs
        chat_history.extend([HumanMessage(content=user_input), AIMessage(content=answer)])
        chat_history = trim_history(chat_history, max_pairs=3)


if __name__ == "__main__":
    main()


