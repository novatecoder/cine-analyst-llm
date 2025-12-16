import os
import json
import re
from typing import TypedDict
from langgraph.graph import StateGraph, END
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from opensearchpy import OpenSearch
from neo4j import GraphDatabase

# ==========================================
# 설정
# ==========================================
VLLM_API_URL = "http://localhost:8000/v1"
VLLM_API_KEY = "EMPTY"
MODEL_NAME = "cine-analyst" # --lora-modules로 지정한 이름

OS_HOST = {'host': 'localhost', 'port': 9200}
NEO_URI = "bolt://localhost:7687"
NEO_AUTH = ("neo4j", "password")

print("🚀 [System] vLLM LangGraph Agent 초기화 중...")

# 연결 초기화
client = OpenAI(base_url=VLLM_API_URL, api_key=VLLM_API_KEY)
embedder = SentenceTransformer('all-MiniLM-L6-v2')
os_client = OpenSearch(hosts=[OS_HOST], use_ssl=False, verify_certs=False, ssl_show_warn=False)
neo_driver = GraphDatabase.driver(NEO_URI, auth=NEO_AUTH)

def call_llm(prompt, max_tokens=256):
    """vLLM API 호출"""
    response = client.chat.completions.create(
        model=MODEL_NAME, # LoRA 어댑터 사용
        messages=[{"role": "user", "content": prompt}],
        temperature=0.01,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()

# ==========================================
# State & Nodes
# ==========================================
class AgentState(TypedDict):
    question: str
    category: str
    context: str
    final_answer: str

def router_node(state: AgentState):
    print(f"\n🚦 [Router] 질문 분석: {state['question']}")
    prompt = f"Classify into 'VECTOR', 'GRAPH', 'BOTH'. Question: {state['question']}. Output ONLY category."
    category = call_llm(prompt, max_tokens=10).upper()
    
    if "BOTH" in category: cat = "BOTH"
    elif "GRAPH" in category: cat = "GRAPH"
    else: cat = "VECTOR"
    
    print(f"   👉 경로: {cat}")
    return {"category": cat}

def vector_retriever_node(state: AgentState):
    print("📘 [Vector Agent] 검색 중...")
    keywords = call_llm(f"Extract keywords from: {state['question']}", max_tokens=20)
    
    vector = embedder.encode(keywords).tolist()
    query = {"size": 3, "query": {"knn": {"overview_vector": {"vector": vector, "k": 3}}}}
    res = os_client.search(index="movies-vector-index", body=query)
    
    results = [f"[Plot] {h['_source']['title']}: {h['_source']['overview'][:100]}..." for h in res['hits']['hits']]
    return {"context": state.get("context", "") + "\n" + "\n".join(results)}

def graph_retriever_node(state: AgentState):
    print("🕸️ [Graph Agent] Cypher 실행 중...")
    schema = "(:Movie {title, release_date})-[:HAS_GENRE]->(:Genre {name})"
    prompt = f"Generate Cypher for: {state['question']}. Schema: {schema}. Return title, date, genres. Limit 5. Output ONLY Query."
    
    cypher = call_llm(prompt, max_tokens=100)
    cypher = re.sub(r"```cypher|```", "", cypher).strip()
    
    try:
        with neo_driver.session() as session:
            result = session.run(cypher)
            data = [str(r.data()) for r in result]
            new_ctx = f"\n[Fact] {', '.join(data)}"
    except Exception as e:
        new_ctx = f"\n[Graph Error] {str(e)}"
    
    return {"context": state.get("context", "") + new_ctx}

def synthesizer_node(state: AgentState):
    print("✍️ [Synthesizer] 답변 작성 중...")
    prompt = f"""Answer in JSON. Question: {state['question']}
    Context: {state['context']}
    JSON Format: {{ "answer": "...", "evidence": [...] }}"""
    answer = call_llm(prompt, max_tokens=512)
    return {"final_answer": answer}

# ==========================================
# Graph Workflow
# ==========================================
workflow = StateGraph(AgentState)
workflow.add_node("router", router_node)
workflow.add_node("vector_search", vector_retriever_node)
workflow.add_node("graph_search", graph_retriever_node)
workflow.add_node("synthesizer", synthesizer_node)

def route_decision(state):
    if state["category"] == "VECTOR": return "vector_search"
    elif state["category"] == "GRAPH": return "graph_search"
    else: return "both"

workflow.set_entry_point("router")
workflow.add_conditional_edges(
    "router", route_decision,
    {"vector_search": "vector_search", "graph_search": "graph_search", "both": "vector_search"}
)

def post_vector_decision(state):
    return "graph_search" if state["category"] == "BOTH" else "synthesizer"

workflow.add_conditional_edges("vector_search", post_vector_decision, {"graph_search": "graph_search", "synthesizer": "synthesizer"})
workflow.add_edge("graph_search", "synthesizer")
workflow.add_edge("synthesizer", END)

app = workflow.compile()

if __name__ == "__main__":
    print("\n🤖 vLLM LangGraph Agent 준비 완료!")

    print(app.get_graph().draw_ascii())
    while True:
        q = input("\n🗣️ 질문 (exit 종료): ")
        if q == "exit": break
        inputs = {"question": q, "context": ""}
        for output in app.stream(inputs): pass
        print(f"\n✅ 답변:\n{output['synthesizer']['final_answer']}")