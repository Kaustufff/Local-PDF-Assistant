# Local-PDF-Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to chat with one or more PDF documents using a local Large Language Model (LLM).

The application extracts text from uploaded PDFs, generates vector embeddings, stores them in a FAISS vector database, retrieves relevant content, and generates accurate responses using a local AI model.

Unlike cloud-based solutions, this project runs entirely on your machine using Ollama, making it free, private, and capable of working offline after the required models are downloaded.

---

## Features

- Upload and query multiple PDF documents
- Local AI inference using Ollama
- Retrieval-Augmented Generation (RAG)
- FAISS vector search
- Conversational memory
- Offline operation after model download
- Streamlit web interface
- Error handling and session validation

---

## Tech Stack

- Python
- Streamlit
- LangChain
- Ollama
- Granite 3.3 2B (optimized for low-memory systems)
- Nomic Embed Text
- FAISS
- PyPDF

---

## Architecture

### Document Processing Pipeline

1. Upload PDF documents
2. Extract text from PDFs
3. Split text into chunks
4. Generate embeddings using `nomic-embed-text`
5. Store embeddings in FAISS

### Query Pipeline

1. User submits a question
2. Relevant chunks are retrieved from FAISS
3. Retrieved context is passed to `granite3.3:2b`
4. LLM generates a contextual response
5. Response is displayed in the chat interface

---

## Workflow

![WorkFlow](workflow.png)

---

## Query Flow

![Query Flow](queryflow.png)

---

## Sample Output

![Output](demos/demo_min.gif)

---

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/codemaker2015/Local-PDF-Assistant.git
cd Local-PDF-Assistant
```

### 2. Install Ollama

Download and install Ollama:

https://ollama.com/download

Verify installation:

```bash
ollama --version
```

### 3. Download Required Models

```bash
ollama pull granite3.3:2b
ollama pull nomic-embed-text
```

Verify:

```bash
ollama list
```

Expected output should contain:

```text
granite3.3:2b
nomic-embed-text
```

### 4. Create Virtual Environment

```bash
python -m venv venv
```

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Start Ollama

If Ollama is not already running:

```bash
ollama serve
```

### 7. Run Application

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

## Usage

### Upload PDFs

Use the sidebar to upload one or more PDF files.

### Process Documents

Click the **Process** button to:

- Extract text
- Generate embeddings
- Build the FAISS index

### Ask Questions

Examples:

```text
Summarize this document.
```

```text
What are the key findings?
```

```text
What conclusions were reached?
```

```text
Explain the methodology used.
```

### Clear Chat

Use the **Clear Chat History** button to start a fresh conversation.

---

## Project Structure

```text
Local-PDF-Assistant/
│
├── app.py
├── htmlTemplates.py
├── requirements.txt
├── requirements_min.txt
├── workflow.png
├── queryflow.png
├── demos/
│   └── demo_min.gif
└── README.md
```

---

## Key Concepts Demonstrated

- Retrieval-Augmented Generation (RAG)
- Semantic Search
- Vector Databases
- Embedding Models
- Conversational AI
- Local LLM Deployment
- LangChain Pipelines
- Streamlit Application Development

---

## Future Improvements

- Source citations
- Persistent vector storage
- Additional document formats
- Multiple model selection
- Hybrid search (keyword + semantic)
- Document metadata filtering

---

## License

This project is intended for educational and learning purposes.