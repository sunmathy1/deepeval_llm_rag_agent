import os
from typing import List, Tuple, Optional
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

class RAGAgent:
    """
    A working RAG Agent based on the DeepEval tutorial structure.
    """
    def __init__(self, 
                 document_paths: List[str] = None, 
                 chunk_size: int = 200, 
                 chunk_overlap: int = 50, 
                 k: int = 2, 
                 model_name: str = "gpt-3.5-turbo"):
        
        self.document_paths = document_paths or []
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.k = k
        self.model_name = model_name
        
        # Initialize the LLM (Using ChatOpenAI for modern GPT models)
        self.llm = ChatOpenAI(model=self.model_name, temperature=0)
        
        # Initialize Embeddings
        self.embeddings = OpenAIEmbeddings()
        
        self.vector_store = None
        
        # Automatically build index if documents are provided
        if self.document_paths:
            self._build_vector_store()

    def _build_vector_store(self):
        """Loads documents, splits them, and indexes them in FAISS."""
        print(f"Loading {len(self.document_paths)} document(s)...")
        documents = []
        
        for path in self.document_paths:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
                    # metadata is useful for tracking sources
                    doc = Document(page_content=text, metadata={"source": path})
                    documents.append(doc)
            else:
                print(f"Warning: File {path} not found.")

        if not documents:
            print("No documents found to index.")
            return

        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, 
            chunk_overlap=self.chunk_overlap
        )
        split_docs = text_splitter.split_documents(documents)

        # Create Vector Store
        self.vector_store = FAISS.from_documents(split_docs, self.embeddings)
        print("Vector store built successfully.")

    def retrieve(self, query: str) -> List[str]:
        """Retrieves the top-k relevant context chunks."""
        if not self.vector_store:
            return ["Error: Vector store is empty. No documents were loaded."]
        
        # Search the vector store
        docs = self.vector_store.similarity_search(query, k=self.k)
        return [d.page_content for d in docs]

    def generate(self, query: str, retrieved_docs: List[str]) -> str:
        """Generates an answer using the LLM and retrieved context."""
        context = "\n\n".join(retrieved_docs)
        
        template = """
        You are a helpful assistant. Answer the query based ONLY on the context provided below.
        If the answer is not in the context, say "I don't have enough information."
        
        Context:
        {context}
        
        Query: 
        {query}
        
        Answer:
        """
        
        prompt = PromptTemplate(template=template, input_variables=["context", "query"])
        formatted_prompt = prompt.format(context=context, query=query)
        
        # Invoke the LLM
        response = self.llm.invoke(formatted_prompt)
        return response.content

    def answer(self, query: str) -> Tuple[str, List[str]]:
        """End-to-end RAG pipeline: Retrieve + Generate."""
        retrieved_docs = self.retrieve(query)
        response = self.generate(query, retrieved_docs)
        return response, retrieved_docs