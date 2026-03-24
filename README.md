# Local RAG System for Company Documents

This project implements a local, offline Retrieval-Augmented Generation (RAG) system using Python, LangChain, FAISS, and a quantized Llama 3.2 model.

## Setup Instructions
1. Clone the repository and create a Python 3.10 virtual environment.
2. Install the dependencies: `pip install -r requirements.txt`
3. Download the `Llama-3.2-1B-Instruct-Q6_K_L.gguf` model and place it in a folder named `models/`.
4. Run the script: `python main.py`

## Architecture & Troubleshooting Notes
During development, several specific optimizations and version fixes were implemented to ensure cross-platform stability:

* **LangChain Modular Architecture:** LangChain recently deprecated several core imports. To future-proof the application, modules were explicitly imported from their new independent packages (`langchain_text_splitters` for the `RecursiveCharacterTextSplitter` and `langchain_core.prompts` for the `PromptTemplate`).
* **Windows Encoding Safety:** Added explicit `utf-8` encoding parameters to the `DirectoryLoader` (`loader_kwargs={'encoding': 'utf-8'}`) to prevent `cp1252` decoding crashes when reading markdown files containing special characters on Windows.
* **C++ Build Bypass:** Standard installation of `llama-cpp-python` requires heavy C++ compilers. To make this project easily deployable, the environment is configured to use pre-built CPU wheels, skipping the CMake build process entirely.