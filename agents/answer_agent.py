from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

def build_answer_agent(api_key):
    """Agent that takes research output and produces a polished answer."""
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key)
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful assistant. Based on this info:\n{info}\n\nAnswer the user clearly:"
    )

    def answer(info):
        response = llm.invoke(prompt.format(info=info))
        return response.content

    return answer
