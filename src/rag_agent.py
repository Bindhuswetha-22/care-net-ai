import os
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document

# Load API key from environment
api_key = os.getenv("OPENAI_API_KEY")

# Embeddings
embeddings = OpenAIEmbeddings(openai_api_key=api_key)

# Vector store
VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "vectorstore")
vectorstore = Chroma(persist_directory=VECTORSTORE_DIR, embedding_function=embeddings)

# Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# LLM
llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0, openai_api_key=api_key)

# Prompt template
prompt = ChatPromptTemplate.from_template(
    """You are a helpful healthcare assistant.
Use the context below to answer the question.

Context:
{context}

Question:
{question}

Answer:"""
)

def ask_health_question(question: str) -> str:
    docs = retriever.get_relevant_documents(question)
    context = "\n".join([doc.page_content for doc in docs])
    response = llm.predict(prompt.format(context=context, question=question))
    return response
