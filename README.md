# DeepEval RAG Agent Starter (based on DeepEval tutorials)

This project implements a RAGAgent following DeepEval's tutorials:
- Developing your RAG Agent: https://deepeval.com/tutorials/rag-qa-agent/development
- Evaluating your RAG components: https://deepeval.com/tutorials/rag-qa-agent/evaluation

Structure:
- `src/my_app/llm_client.py`  -> simple OpenAI LLM client (mock fallback if no API key)
- `src/my_app/rag_agent.py`   -> RAGAgent class: index, retrieve, generate, answer
- `tests/test_rag_agent_eval.py` -> DeepEval tests that evaluate retriever and generator

Quick start:
1. Create & activate venv:
   ```bash
   python3 -m venv .venv
   (or) for windows python -m venv venv

   source .venv/bin/activate or venv\Scripts\activate
   .venv\Scripts\deactivate

   ```
2. Install dependencies (may require additional system libs for faiss/chroma):
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Set OPENAI_API_KEY for embeddings/LLM:
   ```bash
   # Windows
   setx OPENAI_API_KEY="your-api-key-here"
   
   # Linux/Mac
   export OPENAI_API_KEY="your-api-key-here"
   
   # Or create a .env file in the project root:
   # OPENAI_API_KEY=your-api-key-here
   ```
4. Index documents (optional):
   ```bash
   python -c "from my_app.rag_agent import RAGAgent; RAGAgent(['docs/sample.txt']).save_vectorstore('faiss_index')"
   ```
5. Run DeepEval tests:
   ```bash
   deepeval test run tests/test_rag_agent_eval.py
   ```
Notes:
- The generator uses the LLM configured in `RAGAgent` (ChatOpenAI/OpenAI).
- If LangChain/FAISS/Embeddings or OPENAI_API_KEY are missing, the tests include simple fallbacks so you can run locally.
