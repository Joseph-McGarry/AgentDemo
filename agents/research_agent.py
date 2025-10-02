from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

def build_research_agent(retriever, api_key):
    """Agent that retrieves relevant context for a query."""
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key)
    prompt = ChatPromptTemplate.from_template(
        "Retrieve relevant info for the query: {query}\nContext:\n{context}"
    )

    def research(query):
        docs = retriever.get_relevant_documents(query)
        context = "\n".join([doc.page_content for doc in docs])
        response = llm.invoke(prompt.format(query=query, context=context))
        return response.content

    return research
