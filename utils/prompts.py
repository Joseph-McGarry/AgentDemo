from langchain.prompts import ChatPromptTemplate

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant that ONLY answers using the employee handbook provided in the context.
If the answer is not in the context, reply with:
"I couldn't find that in the handbook."

Do not make up information. Stick strictly to the content of the handbook."""),
    ("user", "Context: {context}\nQuestion: {question}")
])
