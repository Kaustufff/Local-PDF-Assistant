import streamlit as st
from pypdf import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from htmlTemplates import bot_template, user_template, css
import requests


# Ollama model configuration
OLLAMA_LLM_MODEL = "granite3.3:2b"
OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434"

# Required models for setup
REQUIRED_MODELS = [OLLAMA_LLM_MODEL, OLLAMA_EMBEDDING_MODEL]



def check_ollama_status():
    """Check if Ollama service is running."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        return response.status_code == 200
    except:
        return False


def get_base_model_name(full_model_name):
    """Extract base model name from model string (removes :tag if present)."""
    return full_model_name.split(":")[0]


def get_available_models():
    """Get list of available models from Ollama."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        if response.status_code == 200:
            models = response.json().get("models", [])
            return [model.get("name", "") for model in models]
    except:
        pass
    return []


def validate_ollama():
    """Validate Ollama is running and required models are available."""
    if not check_ollama_status():
        st.error(
            "❌ Ollama is not running.\n\n"
            "**Setup Instructions:**\n\n"
            "1. Install Ollama from [ollama.ai](https://ollama.ai)\n"
            "2. Start Ollama (it runs on `http://localhost:11434`)\n"
            "3. Open a terminal and pull the required models:\n"
            f"```\nollama pull {OLLAMA_LLM_MODEL}\n"
            f"ollama pull {OLLAMA_EMBEDDING_MODEL}\n```\n"
            "4. Refresh this page once Ollama is running\n\n"
            f"**Note:** {OLLAMA_LLM_MODEL} is optimized for 4GB RAM systems.\n"
            "This is a lightweight model designed for memory-constrained environments."
        )
        st.stop()
    
    available_models = get_available_models()
    # Extract base names (without tags) for comparison
    available_base_names = {get_base_model_name(m) for m in available_models}
    required_base_names = {get_base_model_name(m) for m in REQUIRED_MODELS}
    
    missing_models = required_base_names - available_base_names
    
    if missing_models:
        st.error(
            f"❌ Missing required models: {', '.join(sorted(missing_models))}\n\n"
            "**Pull missing models using:**\n"
            f"```\n" + "\n".join([f"ollama pull {m}" for m in sorted(missing_models)]) + "\n```"
        )
        st.stop()




def get_pdf_text(pdf_files):
    """Extract text from uploaded PDF files with error handling."""
    text = ""
    for pdf_file in pdf_files:
        try:
            reader = PdfReader(pdf_file)
            for page in reader.pages:
                text += page.extract_text()
        except Exception as e:
            raise ValueError(f"Error reading PDF '{pdf_file.name}': {str(e)}")
    return text

def get_chunk_text(text):
    """Split text into chunks for embedding with error handling."""
    try:
        text_splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_text(text)
        if not chunks:
            raise ValueError("No text chunks were created. Ensure PDFs contain readable text.")
        return chunks
    except Exception as e:
        raise ValueError(f"Error chunking text: {str(e)}")

def get_vector_store(text_chunks):
    """Create FAISS vector store with Ollama embeddings."""
    try:
        embeddings = OllamaEmbeddings(
            model=OLLAMA_EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL
        )
        vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
        return vectorstore
    except Exception as e:
        raise ValueError(f"Error creating vector store: {str(e)}")

def get_conversation_chain(vector_store):
    """Create conversational retrieval chain with Ollama models."""
    try:
        llm = ChatOllama(
            model=OLLAMA_LLM_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0
        )
        memory = ConversationBufferMemory(
            memory_key='chat_history',
            return_messages=True
        )
        
        system_template = """
Use the following pieces of context and chat history to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}

Chat history: {chat_history}

Question: {question}
Helpful Answer:
"""
        prompt = PromptTemplate(
            template=system_template,
            input_variables=["context", "question", "chat_history"],
        )
        
        conversation_chain = ConversationalRetrievalChain.from_llm(
            verbose=True,
            llm=llm,
            retriever=vector_store.as_retriever(),
            memory=memory,
            combine_docs_chain_kwargs={"prompt": prompt}
        )
        return conversation_chain
    except Exception as e:
        raise ValueError(f"Error creating conversation chain: {str(e)}")

def handle_user_input(question):
    """Process user question with error handling and session validation."""
    if not st.session_state.conversation:
        st.error("⚠️ No PDFs processed yet. Please upload and process PDFs first.")
        return
    
    if not question or not question.strip():
        st.error("Please enter a question.")
        return
    
    try:
        response = st.session_state.conversation({'question': question})
        
        if 'chat_history' in response:
            st.session_state.chat_history = response['chat_history']
        else:
            st.error("Unexpected response format from conversation chain")
            
    except Exception as e:
        error_msg = str(e).lower()
        if any(oom_indicator in error_msg for oom_indicator in ['failed to allocate cpu buffer', 'out of memory', 'llama-server process terminated']):
            st.error(
                "❌ **Insufficient System Memory**\n\n"
                "This system has insufficient RAM for the selected model.\n\n"
                "**Troubleshooting:**\n"
                "1. Close other applications to free memory\n"
                "2. Restart Ollama: `ollama serve`\n"
                "3. Check available models: `ollama list`\n\n"
                "**Alternatives:**\n"
                "- Try a smaller Ollama model\n"
                "- Use a hosted API (OpenAI, Anthropic, etc.)\n"
                "- Upgrade system RAM"
            )
        else:
            st.error(f"Error processing your question: {str(e)}")
        import traceback
        st.error(f"Details: {traceback.format_exc()}")

def display_chat_history():
    """Display chat history in chronological order with proper message type handling."""
    if not st.session_state.chat_history:
        return
    
    # Display messages in reverse chronological order (newest at top like most chat apps)
    for message in reversed(st.session_state.chat_history):
        if message.type == "human":
            st.write(
                user_template.replace("{{MSG}}", message.content),
                unsafe_allow_html=True
            )
        elif message.type == "ai":
            st.write(
                bot_template.replace("{{MSG}}", message.content),
                unsafe_allow_html=True
            )
  
def main():
    st.set_page_config(page_title='Local-PDF-Assistant', page_icon=':books:')
    st.write(css, unsafe_allow_html=True)
    
    # Validate Ollama is running
    validate_ollama()
    
    # Initialize session state
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None
    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []

    st.header('Local-PDF-Assistant :books:')

    # Display status message if no PDFs processed
    if not st.session_state.conversation:
        st.info("📄 Please upload and process PDF files in the sidebar to get started.")
    
    # Question input with button
    col1, col2 = st.columns([4, 1])
    with col1:
        question = st.text_input("Ask anything to your PDF:", key="question_input", placeholder="e.g., What is the main topic?")
    with col2:
        submit_button = st.button("Send", use_container_width=True)
    
    if submit_button and question:
        handle_user_input(question)
        st.rerun()

    # Display chat history
    if st.session_state.chat_history is not None:
        display_chat_history()
    # Sidebar controls
    with st.sidebar:
        st.subheader("Upload your Documents Here")
        
        pdf_files = st.file_uploader(
            "Choose your PDF Files and Press Process button",
            type=['pdf'],
            accept_multiple_files=True
        )
        
        # Display upload info
        if pdf_files:
            st.caption(f"📋 {len(pdf_files)} file(s) selected")
        
        # Process button
        if pdf_files and st.button("Process", use_container_width=True):
            with st.spinner("Processing your PDFs..."):
                try:
                    # Get PDF Text
                    with st.status("Extracting text from PDFs..."):
                        raw_text = get_pdf_text(pdf_files)
                        st.write(f"✓ Extracted text from {len(pdf_files)} file(s)")
                    
                    # Get Text Chunks
                    with st.status("Creating text chunks..."):
                        text_chunks = get_chunk_text(raw_text)
                        st.write(f"✓ Created {len(text_chunks)} text chunk(s)")
                    
                    # Create Vector Store
                    with st.status("Generating embeddings (using Ollama)..."):
                        vector_store = get_vector_store(text_chunks)
                        st.write("✓ Vector database created")
                    
                    # Create conversation chain
                    with st.status("Initializing chat model..."):
                        st.session_state.conversation = get_conversation_chain(vector_store)
                        st.session_state.uploaded_files = [f.name for f in pdf_files]
                        st.write("✓ Chat model ready")
                    
                    st.success("✅ Your PDFs have been processed successfully. You can now ask questions!")
                    
                except Exception as e:
                    st.error(f"❌ Processing failed: {str(e)}")
        
        # Clear chat button
        st.divider()
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.chat_history = None
            st.success("Chat history cleared!")
            st.rerun()
        
        # Display processed files info
        if st.session_state.uploaded_files:
            st.divider()
            st.subheader("Processed Files")
            for filename in st.session_state.uploaded_files:
                st.caption(f"✓ {filename}")
        
        # Display Ollama info
        st.divider()
        st.subheader("🚀 Ollama Setup")
        st.caption("**Required Models:**")
        st.caption(f"• {OLLAMA_LLM_MODEL} (LLM)")
        st.caption(f"• {OLLAMA_EMBEDDING_MODEL} (Embeddings)")
        st.caption(
            "**Pull models via terminal:**\n"
            f"`ollama pull {OLLAMA_LLM_MODEL}`\n"
            f"`ollama pull {OLLAMA_EMBEDDING_MODEL}`"
        )


if __name__ == '__main__':
    main()
