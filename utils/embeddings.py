from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from utils.config import settings

def build_vectorstore(file_path: str):
    """Load, split, embed, and store data from a PDF in FAISS."""
    
    loader = PyPDFLoader(file_path)
    documents = loader.load() 
    
    splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 3})
