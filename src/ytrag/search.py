
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from .vectorstore import FaissVectorStore
from .data_loader import load_all_documents


# Load environment variables from the project's root folder
env_path = Path(__file__).resolve().parents[2] / ".env"

load_dotenv(dotenv_path=env_path, override=True)


class RAGSearch:

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "openai/gpt-oss-20b"
    ):

        self.vectorstore = FaissVectorStore(
            persist_dir=persist_dir,
            embedding_model=embedding_model
        )

        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")

        if os.path.exists(faiss_path) and os.path.exists(meta_path):

            print("[INFO] Loading existing vector store...")
            self.vectorstore.load()

        else:

            print("[INFO] Building new vector store...")

            docs = load_all_documents("data")

            if not docs:
                raise ValueError("No documents found in the data directory.")

            self.vectorstore.build_from_documents(docs)

        # Initialize Groq LLM
        groq_api_key = os.getenv("GROQ_API_KEY")

        if not groq_api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Check your .env file."
            )

        self.llm = ChatGroq(
            api_key=groq_api_key,
            model=llm_model
        )

        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def search_and_summarize(
        self,
        query: str,
        top_k: int = 5
    ) -> str:

        print(f"[INFO] Searching for: {query}")

        results = self.vectorstore.query(query, top_k=top_k)

        texts = [
            r["metadata"].get("text", "")
            for r in results
            if r["metadata"]
        ]

        context = "\n\n".join(texts)

        if not context:
            return "No relevant documents found."

        prompt = f"""
        Answer the following query using the provided context.

        Query:
        {query}

        Context:
        {context}

        Instructions:
        - Use the context to answer the query.
        - Do not invent information.
        - If the answer is not available in the context,
          clearly mention that.

        Answer:
        """

        response = self.llm.invoke(prompt)

        return response.content
