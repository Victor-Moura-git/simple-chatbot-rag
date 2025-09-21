## Chatbot RAG (Python + LangChain)

Chatbot com IA generativa usando LangChain e RAG (Retrieval-Augmented Generation).
Usa modelos locais via Ollama (sem custo), suporta ingestão de PDF/HTML/Markdown,
cria um índice vetorial local (FAISS) e responde com base nos documentos, mantendo
memória das últimas 3 perguntas.

### Requisitos
- Python 3.9+
- Ollama instalado e rodando

### Instalação
1. (Opcional) Crie e ative um virtualenv
```bash
python3 -m venv .venv
source .venv/bin/activate
```
2. Instale as dependências
```bash
pip install -r requirements.txt
```
3. Instale o Ollama (se ainda não tiver):
   - macOS: `brew install ollama`
   - Linux/macOS: `curl -fsSL https://ollama.com/install.sh | sh`
   - Depois, inicie o serviço: `ollama serve` (ou abra o app no macOS)

4. Baixe os modelos recomendados:
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### Ingestão de documentos
Coloque seus arquivos em uma pasta (ex.: `documentos/`) e execute:
```bash
python ingest.py --path /caminho/para/sua/pasta/de/documentos
```
Suporta extensões: `.pdf`, `.html`, `.htm`, `.md`.
O índice será salvo em `storage/faiss_index/` dentro do projeto.

### Executar o chat
Após a ingestão, inicie o chat:
```bash
python chat.py
```
- Digite sua pergunta e pressione Enter
- Use `/exit` para sair

### Observações
- O chat mantém memória das últimas 3 interações (perguntas e respostas) para melhorar o contexto.
- Modelo de chat padrão: `llama3.2:3b` (ajuste em `chat.py`).
- Modelo de embeddings padrão: `nomic-embed-text` (ajuste em `ingest.py`/`chat.py`).
- Se quiser reindexar, rode novamente o `ingest.py` após adicionar/alterar documentos.


