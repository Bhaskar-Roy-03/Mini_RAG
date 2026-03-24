import os
from langchain_community.llms import LlamaCpp
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate

# --- 1. SETTINGS ---
MODEL_PATH = "./models/Llama-3.2-1B-Instruct-Q6_K_L.gguf"
DOCS_DIR = "./docs"
INDEX_PATH = "faiss_index"

# --- 2. LOAD EMBEDDINGS (For reading the documents) ---
print("⏳ Loading Document Reader (all-MiniLM-L6-v2)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def setup_database():
    if not os.path.exists(INDEX_PATH):
        print("📦 First run: Reading your docs and building the database...")
        
        # FIXED: Added utf-8 encoding so Windows doesn't panic on special characters
        loader = DirectoryLoader(DOCS_DIR, glob="./*.md", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
        raw_docs = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        docs = text_splitter.split_documents(raw_docs)
        
        vector_db = FAISS.from_documents(docs, embeddings)
        vector_db.save_local(INDEX_PATH)
        print("✅ Database built!")
        return vector_db
    else:
        print("✅ Loading existing database...")
        return FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)

# --- 3. LOAD AI MODEL ---
print("⏳ Loading Llama AI Model into RAM...")
if not os.path.exists(MODEL_PATH):
    print(f"\n❌ ERROR: I cannot find the model file!\nMake sure {MODEL_PATH} exists.")
    exit()

llm = LlamaCpp(
    model_path=MODEL_PATH, 
    n_ctx=2048,       
    n_threads=4,      
    temperature=0.1,  
    verbose=False
)

# --- 4. START CHATTING ---
template = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a helpful assistant. Answer ONLY using the context provided below. Be concise.
Context: {context}<|eot_id|><|start_header_id|>user<|end_header_id|>
{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

QA_PROMPT = PromptTemplate.from_template(template)

def chat():
    db = setup_database()
    print("\n" + "="*50)
    print("🚀 Local RAG System Ready! Type 'exit' to quit.")
    print("="*50)
    
    while True:
        query = input("\n💬 Ask a question: ")
        if query.lower() in ['exit', 'quit']: 
            break
        
        docs = db.similarity_search(query, k=2)
        context = "\n".join([d.page_content for d in docs])
        
        print("\n🤖 Thinking...")
        formatted_prompt = QA_PROMPT.format(context=context, question=query)
        response = llm.invoke(formatted_prompt)
        
        print("-" * 40)
        print(f"ANSWER:\n{response.strip()}")
        print("-" * 40)

if __name__ == "__main__":
    chat()