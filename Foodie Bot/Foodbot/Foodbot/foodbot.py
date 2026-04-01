import ollama
import gradio as gr
import os
from langchain_community.document_loaders import CSVLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

# --- Configuration ---
# CRITICAL CHANGE: Switching to the Llama 3 8B model with Q2_K quantization.
# This is the smallest Llama 3 variant available, which should fit into your
# available memory (4.3 GiB) and provide a performance increase over the
# standard Q4_0 or Q4_K quantizations.
OLLAMA_MODEL = "llama3:8b-instruct-q2_K"
CSV_FILE_PATH = "foodbot_faq.csv"

# Initialize retriever to None for error handling
retriever = None

# --- Step 0: Ensure Ollama and Chroma are installed ---
try:
    # Check if the CSV file exists
    if not os.path.exists(CSV_FILE_PATH):
        raise FileNotFoundError(f"Error: The file '{CSV_FILE_PATH}' was not found. Make sure it is in the same directory.")
    
    # Initialize the embedding function
    embedding = OllamaEmbeddings(model=OLLAMA_MODEL)
    
except Exception as e:
    # Use a print statement instead of raising to allow the script to proceed to setup and offer helpful instructions
    print(f"--- Initialization Error ---")
    print(f"Could not initialize Ollama Embeddings or find CSV file.")
    print(f"1. Ensure Ollama server is running (check system tray/services).")
    print(f"2. Run 'ollama pull {OLLAMA_MODEL}' in your terminal.")
    print(f"3. Ensure '{CSV_FILE_PATH}' is in the script's directory.")
    print(f"Original error: {e}")
    # retriever remains None if initialization fails

# Step 1: Load your FAQ/knowledge base CSV file with questions and answers
print(f"Loading data from {CSV_FILE_PATH}...")
loader = CSVLoader(file_path=CSV_FILE_PATH)
documents = loader.load()

# Step 2: Create vector store using the loaded documents and Ollama embeddings
print(f"Creating Chroma vector store using {OLLAMA_MODEL} for embeddings. This may take a moment...")
try:
    # We use the raw documents since splitting simple Q&A CSVs is often unnecessary and can cause issues.
    db = Chroma.from_documents(documents, embedding)
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 3})  # Top-3 relevant docs
    print("Vector store created successfully.")
except Exception as e:
    # Catching a potential failure during DB creation due to Ollama connection or memory issues
    print(f"FATAL ERROR during Chroma/Ollama initialization: {e}")
    retriever = None

# Step 3: Define RAG chatbot logic function
def chat_with_rag_bot(message, history):
    global retriever
    if retriever is None:
        return f"Initialization failed. Please check your console for errors, ensure the Ollama server is running, and confirm the model '{OLLAMA_MODEL}' is downloaded."

    # Retrieve context documents relevant to user query
    context_docs = retriever.get_relevant_documents(message)
    context = "\n\n".join(doc.page_content for doc in context_docs)

    # Compose prompt with context and user query
    system_prompt = f"""You are FoodBot, an assistant for a food delivery website.
Use the following context to answer user questions:
{context}

Answer the question accurately and concisely.
If unsure, say you don't know and suggest contacting support."""

    # Build messages for Ollama chat (system prompt + conversation)
    messages = [{"role": "system", "content": system_prompt}]
    for h in history:
        messages.append({"role": "user", "content": h[0]})
        if h[1]:
            messages.append({"role": "assistant", "content": h[1]})
    messages.append({"role": "user", "content": message})

    # Get assistant reply from Ollama LLM
    try:
        response = ollama.chat(model=OLLAMA_MODEL, messages=messages)
        return response['message']['content']
    except ollama.ResponseError as e:
        # Catch connection errors or model loading issues during the chat itself
        return f"Ollama connection error: {e}. Please ensure the Ollama server is running and the model '{OLLAMA_MODEL}' is downloaded."


# Step 4: Setup Gradio interface
with gr.Blocks(title="FoodBot RAG Assistant") as demo:
    gr.Markdown(
        f"""
        # 🍔 FoodBot RAG Assistant
        Ask questions about food items, delivery times, payment, and offers based on the `foodbot_faq.csv` data.
        The backend uses Ollama with the **{OLLAMA_MODEL}** model.
        """
    )
    chatbot = gr.Chatbot(height=400, label="FoodBot")
    msg = gr.Textbox(placeholder="Ask your food delivery question here...")
    clear = gr.Button("Clear")

    def user(user_message, history):
        # Clears the textbox and appends the user message to history with a None placeholder for bot's response
        return "", history + [[user_message, None]]

    def bot(history):
        # Calls the RAG function to get the bot's response and updates the history
        history[-1][1] = chat_with_rag_bot(history[-1][0], history[:-1])
        return history

    # Setup interaction flow
    msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
        bot, chatbot, chatbot
    )
    clear.click(lambda: None, None, chatbot, queue=False)

if __name__ == "__main__":
    # Ensure the script runs the web interface
    demo.launch()
