import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough


api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not set in environment")

# Embeddings
embeddings = OpenAIEmbeddings(openai_api_key=api_key)

# Vector store directory
VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "vectorstore")
vectorstore = Chroma(persist_directory=VECTORSTORE_DIR, embedding_function=embeddings)

# Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0, api_key=api_key)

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
    """Get answer from the LLM using vectorstore context."""
    docs = retriever.get_relevant_documents(question)
    context = "\n".join([doc.page_content for doc in docs])
    # Use predict (synchronous)
    response = llm.predict(prompt.format(context=context, question=question))
    return response