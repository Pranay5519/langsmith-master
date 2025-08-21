# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv langsmith

import os
from pathlib import Path
from dotenv import load_dotenv

from langsmith import traceable

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# ---------- environment ----------
# Make sure these are set:
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=...
# LANGCHAIN_PROJECT=pdf_rag_demo
os.environ["LANGCHAIN_PROJECT"] = "Rag Chatbot"
load_dotenv()

PDF_PATH = "islr.pdf"  # change to your file

# ---------- helpers ----------
def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# ---------- pipeline ----------
@traceable(name="pdf_rag_full_run", tags=["RAG"])
def setup_pipeline_and_query(pdf_path: str, question: str):
    # 1. Load PDF
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # 2. Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = splitter.split_documents(docs)

    # 3. Embed + Vectorstore
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vs = FAISS.from_documents(splits, emb)

    # 4. Retriever
    retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    # 5. Prompt + LLM chain
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
        ("human", "Question: {question}\n\nContext:\n{context}")
    ])
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    parallel = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })

    chain = parallel | prompt | llm | StrOutputParser()

    # 6. Run query — still under this traced function
    return chain.invoke(
        question,
        config={"run_name": "pdf_rag_query", "tags": ["qa"]}
    )

# ---------- CLI ----------
if __name__ == "__main__":
    print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
    q = input("\nQ: ").strip()
    ans = setup_pipeline_and_query(PDF_PATH, q)
    print("\nA:", ans)
