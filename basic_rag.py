"""
Basic RAG Pipeline Implementation (Local Ollama + HF Embeddings)
"""

import os
from typing import List, Dict
import time

from langchain_community.document_loaders import (
    PyPDFLoader,
    WebBaseLoader,
    TextLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.embeddings import FastEmbedEmbeddings

from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


class BasicRAG:
    """
    Basic RAG Pipeline with document loading, vector storage, and retrieval
    using local embeddings + local LLM (Ollama).
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize RAG pipeline

        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks = []
        self.vectorstore = None
        self.qa_chain = None

    def load_documents(self, paths: List[str], doc_type: str = "pdf") -> None:
        """
        Load documents from various sources

        Args:
            paths: List of file paths or URLs
            doc_type: Type of document ("pdf", "web", "txt")
        """
        all_documents = []

        for path in paths:
            print(f"Loading document: {path}")

            try:
                if doc_type == "pdf":
                    loader = PyPDFLoader(path)
                elif doc_type == "web":
                    loader = WebBaseLoader(path)
                elif doc_type == "txt":
                    loader = TextLoader(path)
                else:
                    raise ValueError(f"Unsupported document type: {doc_type}")

                documents = loader.load()
                all_documents.extend(documents)
                print(f"✓ Loaded {len(documents)} pages/sections from {path}")

            except Exception as e:
                print(f"✗ Error loading {path}: {str(e)}")

        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

        self.chunks = text_splitter.split_documents(all_documents)
        print(f"\n✓ Total chunks created: {len(self.chunks)}")

    def create_vectorstore(self, persist_directory: str = "./chroma_db") -> None:
        """
        Create vector store from document chunks

        Args:
            persist_directory: Directory to persist the vector database
        """
        if not self.chunks:
            raise ValueError("No documents loaded. Call load_documents() first.")

        print("\nCreating vector embeddings (all-MiniLM-L6-v2)...")
        # embeddings = HuggingFaceEmbeddings(
        #     model_name="sentence-transformers/all-MiniLM-L6-v2"
        # )
        
        print("\nCreating vector embeddings with FastEmbed...")
        embeddings = FastEmbedEmbeddings()  # default local model


        # Create and persist vector store
        self.vectorstore = Chroma.from_documents(
            documents=self.chunks,
            embedding=embeddings,
            persist_directory=persist_directory,
        )

        print(f"✓ Vector store created with {len(self.chunks)} chunks")
        print(f"✓ Database persisted at: {persist_directory}")

    def load_vectorstore(self, persist_directory: str = "./chroma_db") -> None:
        """
        Load existing vector store

        Args:
            persist_directory: Directory where vector database is stored
        """
        print("\nLoading existing vector store with HF embeddings...")
        # embeddings = HuggingFaceEmbeddings(
        #     model_name="sentence-transformers/all-MiniLM-L6-v2"
        # )
        print("\nLoading existing vector store with FastEmbed...")
        embeddings = FastEmbedEmbeddings()


        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings,
        )
        print("✓ Vector store loaded successfully")

    def setup_chain(self, k: int = 3, temperature: float = 0.0) -> None:
        """
        Setup the retrieval QA chain

        Args:
            k: Number of documents to retrieve
            temperature: LLM temperature (0 = deterministic)
        """
        if not self.vectorstore:
            raise ValueError(
                "Vector store not initialized. Call create_vectorstore() or load_vectorstore() first."
            )

        # Custom prompt template
        prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.
Always base your answer strictly on the provided context.

Context:
{context}

Question: {question}

Helpful Answer:"""

        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )

        # Initialize local LLM via Ollama
        llm = ChatOllama(
            model="llama3.1",  # make sure you ran: ollama pull llama3.1
            temperature=temperature,
        )

        # Create retrieval chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(
                search_type="similarity", search_kwargs={"k": k}
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT},
        )

        print(f"\n✓ QA Chain setup complete (retrieving top {k} documents)")

    def query(self, question: str, verbose: bool = True) -> Dict:
        """
        Query the RAG system

        Args:
            question: User question
            verbose: Print detailed results

        Returns:
            Dictionary with result and source documents
        """
        if not self.qa_chain:
            raise ValueError("QA chain not initialized. Call setup_chain() first.")

        print(f"\n{'=' * 80}")
        print(f"QUERY: {question}")
        print(f"{'=' * 80}")

        start_time = time.time()
        response = self.qa_chain({"query": question})
        elapsed_time = time.time() - start_time

        if verbose:
            print(f"\nANSWER:\n{response['result']}")
            print(f"\n{'=' * 80}")
            print(f"SOURCE DOCUMENTS ({len(response['source_documents'])}):")
            print(f"{'=' * 80}")

            for i, doc in enumerate(response["source_documents"], 1):
                print(f"\n[Source {i}]")
                print(f"Content: {doc.page_content[:200]}...")
                print(f"Metadata: {doc.metadata}")

            print(f"\n⏱️  Response time: {elapsed_time:.2f} seconds")

        return response

    def similarity_search(self, query: str, k: int = 3) -> List:
        """
        Perform similarity search without LLM generation

        Args:
            query: Search query
            k: Number of results

        Returns:
            List of similar documents
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized.")

        results = self.vectorstore.similarity_search(query, k=k)

        print(f"\n{'=' * 80}")
        print(f"SIMILARITY SEARCH: {query}")
        print(f"{'=' * 80}")

        for i, doc in enumerate(results, 1):
            print(f"\n[Result {i}]")
            print(f"Content: {doc.page_content[:300]}...")
            print(f"Metadata: {doc.metadata}")

        return results


def demo_basic_rag():
    """
    Demonstration of basic RAG functionality
    """
    print("=" * 80)
    print("BASIC RAG PIPELINE DEMO (Local)")
    print("=" * 80)

    # Initialize RAG
    rag = BasicRAG(chunk_size=1000, chunk_overlap=200)

    # Load documents (adjust paths as needed)
    document_paths = [
        "documents/sample1.pdf",
        # Add more document paths here
    ]

    rag.load_documents(document_paths, doc_type="pdf")

    # Create vector store
    rag.create_vectorstore(persist_directory="./chroma_db")

    # Setup QA chain
    rag.setup_chain(k=3, temperature=0.0)

    # Test queries
    test_queries = [
        "What is the main topic of the document?",
        "Can you summarize the key findings?",
        "What are the conclusions?",
    ]

    for query in test_queries:
        rag.query(query)
        print("\n")


def demo_load_existing():
    """
    Demo loading an existing vector store
    """
    print("Loading existing vector store...")

    rag = BasicRAG()
    rag.load_vectorstore("./chroma_db")
    rag.setup_chain(k=3, temperature=0.0)

    # Query
    rag.query("What is this document about?")


if __name__ == "__main__":
    # Run the demo
    demo_basic_rag()
    # Or use interactive mode:
    # demo_load_existing()
