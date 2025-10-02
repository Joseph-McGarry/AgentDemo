# Multi-Agent Demo with LangGraph & LangChain

This project demonstrates a simple **multi-agent AI system**:
- **Research Agent** retrieves context from a vector database.
- **Answer Agent** generates a polished response.

## Features
- LangChain + LangGraph orchestration
- OpenAI embeddings & generation
- FAISS vector database
- Configurable via `.env`

## Setup
```bash
pip install -r requirements.txt

OPENAI_API_KEY=your_api_key_here

python demo.py
```