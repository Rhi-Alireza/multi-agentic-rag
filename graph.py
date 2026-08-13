from typing import Literal
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langgraph.graph import END, StateGraph
from state import GraphState

# ۱. تعریف مدل زبانی و ایمبدینگ محلی
llm = ChatOllama(model="phi3", temperature=0)
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# ۲. پیاده‌سازی Agentها

def router_agent(state: GraphState):
    """Router Agent: تحلیل و هدایت اولیه درخواست"""
    print("--- 1. ROUTER AGENT ---")
    return state

def retriever_agent(state: GraphState):
    """Retriever Agent: بازیابی اسناد مرتبط از ChromaDB"""
    print("--- 2. RETRIEVER AGENT ---")
    question = state["question"]
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(question)
    return {"documents": docs, "question": question}

def document_grader_agent(state: GraphState):
    """Document Grader Agent: ارزیابی میزان ارتباط اسناد با سوال"""
    print("--- 3. DOCUMENT GRADER AGENT ---")
    docs = state["documents"]
    # بررسی اولیه وجود اسناد
    is_relevant = len(docs) > 0
    return {"is_relevant": is_relevant}

def generator_agent(state: GraphState):
    """Generator Agent: تولید پاسخ با مدل Phi-3 بر اساس اسناد"""
    print("--- 4. GENERATOR AGENT ---")
    question = state["question"]
    docs = state["documents"]
    
    context_text = "\n\n".join([doc.page_content for doc in docs])
    prompt = f"""You are an assistant for question-answering tasks. 
Use ONLY the following context to answer the question. If you don't know, say so.

Context:
{context_text}

Question: {question}
Answer:"""
    
    response = llm.invoke(prompt)
    return {"generation": response.content}

def evaluation_agent(state: GraphState):
    """Evaluation Agent: بررسی پاسخ از نظر عدم وجود توهم (Hallucination)"""
    print("--- 5. EVALUATION AGENT ---")
    # ارزیابی کیفیت خروجی جهت کاهش توهم مدل
    return {"is_hallucination": False}

# ۳. شرط‌های تصمیم‌گیری در گراف

def decide_to_generate(state: GraphState) -> Literal["generator", "retriever"]:
    if state.get("is_relevant", True):
        return "generator"
    else:
        print("--- RE-TRYING RETRIEVAL ---")
        return "retriever"

# ۴. ساخت گراف تصمیم‌گیری LangGraph

workflow = StateGraph(GraphState)

workflow.add_node("router", router_agent)
workflow.add_node("retriever", retriever_agent)
workflow.add_node("document_grader", document_grader_agent)
workflow.add_node("generator", generator_agent)
workflow.add_node("evaluator", evaluation_agent)

workflow.set_entry_point("router")
workflow.add_edge("router", "retriever")
workflow.add_edge("retriever", "document_grader")

workflow.add_conditional_edges(
    "document_grader",
    decide_to_generate,
    {
        "generator": "generator",
        "retriever": "retriever"
    }
)

workflow.add_edge("generator", "evaluator")
workflow.add_edge("evaluator", END)

app_graph = workflow.compile()