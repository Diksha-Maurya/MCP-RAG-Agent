import re
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


GLOSSARY = {
    "rag": "Retrieval-Augmented Generation",
    "llm": "Large Language Model",
    "vector store": "A database that stores text as numerical embeddings for efficient similarity search",
    "embeddings": "Numerical representations of text capturing semantic meaning"
}

def is_short_query(q: str) -> bool:
    ql = q.lower().strip()
    return (
        len(ql.split()) <= 3
        or any(phrase in ql for phrase in ["full form", "define", "what is", "stand for"])
    )

vs = None
llm = None
rag_chain = None


def create_rag_chain():
    global vs, llm

    URLS = [
        "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
        "https://python.langchain.com/docs/expression_language/how_to/rag",
        "https://python.langchain.com/docs/how_to#retrieval",
    ]
    docs = []
    for u in URLS:
        docs.extend(WebBaseLoader(u).load())

    # Text splitting/chunking
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=100)
    splits = text_splitter.split_documents(docs)

    # Vector store
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vs_local = Chroma.from_documents(
        documents=splits,
        embedding=emb,
        persist_directory="chroma_db")

    # Retriever
    retriever = vs_local.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 6}
    )

    # Model
    model_id = "google/flan-t5-large"
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    gen_pipe = pipeline(
        "text2text-generation",
        model=mdl,
        tokenizer=tok,
        max_new_tokens=200,
        min_new_tokens=40,
        truncation=True,
        do_sample=False,
        num_beams=3,
    )
    llm_local = HuggingFacePipeline(pipeline=gen_pipe)

    def join_docs(docs):
        text = "\n".join(d.page_content for d in docs)
        text = re.sub(r'\[edit\]', '', text)
        text = re.sub(r'\[\d+\]', '', text)
        text = re.sub(
            r'(?m)^\s*(Contents|See also|References|External links|This page was last edited.*)\s*$',
            '',
            text,
        )
        text = re.sub(r'\s+', ' ', text).strip()
        return text


    prompt = PromptTemplate.from_template(
        "You are an assistant for question-answering tasks. "
        "Use ONLY the provided context to answer clearly and concisely. "
        "If the answer is not in the context, say 'I don't know.' "
        "Do not copy the context verbatim. Provide a synthesized response tailored to the question. "
        "Ignore any markdown like '[edit]' or citation numbers like '[1]'. "
        "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )

    chain = (
        {
            "context": retriever | join_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm_local
    )

    # Set globals
    global vs, llm
    vs = vs_local
    llm = llm_local
    return chain


def short_answer(q: str) -> str:
    ql = q.lower()
    for k, v in GLOSSARY.items():
        if k in ql:
            return v

    base = vs.as_retriever(search_type="similarity", search_kwargs={"k": 1})

    def join_docs(docs):
        text = "\n".join(d.page_content for d in docs)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    short_prompt = PromptTemplate.from_template(
        "Provide a ONE-SENTENCE definition or the expanded form if the question asks for it. "
        "Use the context if needed. If unknown from the context, say 'I don't know.'\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    chain = (
        {
            "context": base | join_docs,
            "question": RunnablePassthrough(),
        }
        | short_prompt
        | llm
    )
    result = str(chain.invoke(q))
    return result


def get_answer(question: str) -> str:
    """Main entrypoint we’ll call from MCP."""
    q = question.strip()
    if is_short_query(q):
        return short_answer(q)

    docs = vs.as_retriever(
        search_type="similarity", search_kwargs={"k": 6}
    ).invoke(q)
    result = str(rag_chain.invoke(q))
    return result


print("Initializing RAG chain…")
rag_chain = create_rag_chain()
print("RAG chain ready. Ask me anything about RAG!")
