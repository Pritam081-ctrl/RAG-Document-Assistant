from ytrag.data_loader import load_all_documents
from ytrag.vectorstore import FaissVectorStore
from ytrag.search import RAGSearch

## Example usage

if __name__=="__main__":
    #docs=load_all_documents("data")
    store=FaissVectorStore("faiss_store")
    #store.build_from_documents(docs)
    store.load()
    #print(store.query("What is headstock?",top_k=3))

    rag_search=RAGSearch()
    query="What is headstock?"
    summary=rag_search.search_and_summarize(query,top_k=3)
    print("Summary:",summary)