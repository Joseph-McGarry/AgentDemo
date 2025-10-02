from utils.embeddings import build_vectorstore
from utils.prompts import qa_prompt
from utils.query_helpers import normalize_query
from utils.alias_extractor import load_or_update_aliases
from utils.config import settings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA

def main():
    retriever = build_vectorstore(str(settings.PDF_FILE))
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    docs = retriever.vectorstore.docstore._dict.values()
    aliases = load_or_update_aliases(list(docs), llm)
    print("✅ Loaded aliases:", aliases)

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": qa_prompt}
    )

    while True:
        query = input("\nAsk a question (or type 'exit' to quit): ")
        if query.lower() == "exit":
            break

        query = normalize_query(query, aliases)
        result = qa.invoke(query)

        print("\nAnswer:", result["result"])
        for doc in result.get("source_documents", []):
            print(f"Source: page {doc.metadata.get('page', 'unknown')}")

if __name__ == "__main__":
    main()
