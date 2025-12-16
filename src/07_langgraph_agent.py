import os
import json
import re
from typing import TypedDict, Literal

from langgraph.graph import StateGraph, END
from unsloth import FastLanguageModel
from sentence_transformers import SentenceTransformer
from opensearchpy import OpenSearch
from neo4j import GraphDatabase

# ==========================================
# 1. 설정 및 모델 초기화 (이전과 동일)
# ==========================================
ADAPTER_PATH = "models/tuned_adapter"
OS_HOST = {'host': 'localhost', 'port': 9200}
NEO_URI = "bolt://localhost:7687"
NEO_AUTH = ("neo4j", "password")

print("🚀 [System] LangGraph Agent 초기화 중...")

# DB 연결
os_client = OpenSearch(hosts=[OS_HOST], use_ssl=False, verify_certs=False, ssl_show_warn=False)
neo_driver = GraphDatabase.driver(NEO_URI, auth=NEO_AUTH)

# 모델 로드
embedder = SentenceTransformer('all-MiniLM-L6-v2')
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=ADAPTER_PATH,
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

def call_llm(prompt, max_tokens=256, temp=0.01):
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to("cuda")
    outputs = model.generate(
        input_ids=inputs, max_new_tokens=max_tokens, use_cache=True, temperature=temp
    )
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    return decoded.split("assistant\n")[-1].strip()

# ==========================================
# 2. State 정의 (에이전트끼리 공유할 메모리)
# ==========================================
class AgentState(TypedDict):
    question: str       # 사용자 질문
    category: str       # Router가 판단한 분류 (VECTOR, GRAPH, BOTH)
    context: str        # 검색된 결과 누적
    final_answer: str   # 최종 답변

# ==========================================
# 3. Node 정의 (각 에이전트의 역할)
# ==========================================

def router_node(state: AgentState):
    """질문을 분석하여 카테고리를 결정하는 라우터"""
    print(f"\n🚦 [Router] 질문 분석: {state['question']}")
    prompt = f"""Classify the question into: 'VECTOR' (plot/mood), 'GRAPH' (facts/metadata), or 'BOTH'.
    Question: {state['question']}
    Output ONLY the category name."""
    
    category = call_llm(prompt, max_tokens=10).upper()
    if "BOTH" in category: category = "BOTH"
    elif "GRAPH" in category: category = "GRAPH"
    else: category = "VECTOR"
    
    print(f"   👉 결정된 경로: {category}")
    return {"category": category}

def vector_retriever_node(state: AgentState):
    """OpenSearch 검색"""
    print("📘 [Vector Agent] 검색 수행 중...")
    # 키워드 추출
    prompt = f"Extract search keywords from: {state['question']}"
    keywords = call_llm(prompt, max_tokens=20)
    
    # 임베딩 & 검색
    vector = embedder.encode(keywords).tolist()
    query = {"size": 3, "query": {"knn": {"overview_vector": {"vector": vector, "k": 3}}}}
    res = os_client.search(index="movies-vector-index", body=query)
    
    results = [f"[Plot] {h['_source']['title']}: {h['_source']['overview'][:100]}..." for h in res['hits']['hits']]
    new_context = "\n".join(results)
    
    # 기존 context가 있으면 이어붙임
    current_context = state.get("context", "")
    return {"context": current_context + "\n" + new_context}

def graph_retriever_node(state: AgentState):
    """Neo4j 검색 (Cypher 생성)"""
    print("🕸️ [Graph Agent] Cypher 생성 및 조회 중...")
    schema = "(:Movie {title, release_date})-[:HAS_GENRE]->(:Genre {name})"
    prompt = f"""Generate Cypher query for: {state['question']}
    Schema: {schema}
    Use CONTAINS. Return m.title, m.release_date, collect(g.name). Limit 5.
    Output ONLY Query."""
    
    cypher = call_llm(prompt, max_tokens=100)
    cypher = re.sub(r"```cypher|```", "", cypher).strip()
    
    try:
        with neo_driver.session() as session:
            result = session.run(cypher)
            data = [str(r.data()) for r in result]
            new_context = f"\n[Fact] {', '.join(data)}"
    except Exception as e:
        new_context = f"\n[Graph Error] {str(e)}"

    current_context = state.get("context", "")
    return {"context": current_context + new_context}

def synthesizer_node(state: AgentState):
    """최종 답변 생성"""
    print("✍️ [Synthesizer] 최종 답변 작성 중...")
    prompt = f"""Based on the context, answer the user's question in JSON format.
    Question: {state['question']}
    Context: {state['context']}
    
    JSON Format: {{ "answer": "...", "evidence": [...] }}
    """
    answer = call_llm(prompt, max_tokens=512)
    return {"final_answer": answer}

# ==========================================
# 4. Graph Construction (워크플로우 연결)
# ==========================================
workflow = StateGraph(AgentState)

# 노드 등록
workflow.add_node("router", router_node)
workflow.add_node("vector_search", vector_retriever_node)
workflow.add_node("graph_search", graph_retriever_node)
workflow.add_node("synthesizer", synthesizer_node)

# 엣지(흐름) 정의 함수
def route_decision(state):
    if state["category"] == "VECTOR":
        return "vector_search"
    elif state["category"] == "GRAPH":
        return "graph_search"
    else:
        return "both" # 둘 다 실행하는 경로

# 워크플로우 조립
workflow.set_entry_point("router")

# 조건부 분기 (Router -> Next Node)
workflow.add_conditional_edges(
    "router",
    route_decision,
    {
        "vector_search": "vector_search",
        "graph_search": "graph_search",
        "both": "vector_search" # BOTH일 경우 Vector 먼저 실행
    }
)

# BOTH일 경우: Vector -> Graph (순차 실행으로 Context 누적)
workflow.add_edge("vector_search", "graph_search") 

# 각 검색 노드 -> 최종 생성기
# (주의: BOTH일 때는 Vector->Graph->Synthesizer 흐름을 타야 하므로, 
#  Graph에서는 무조건 Synthesizer로 가고, 
#  Vector에서는 '단독 실행'일 때만 Synthesizer로 가야 함. 
#  하지만 LangGraph의 단순화를 위해 여기서는 Vector가 끝나면 조건부로 Graph를 갈지 말지 정하는게 맞으나,
#  위에서 BOTH 처리를 Vector->Graph로 이었으므로, 
#  Graph 뒤에는 Synthesizer를 붙이고, 
#  Vector 뒤에는 'Graph를 안 갈 경우' Synthesizer를 붙여야 함.)

# 쉬운 구현을 위해: 
# Router -> (Vector) -> Synthesizer
# Router -> (Graph) -> Synthesizer
# Router -> (Vector) -> (Graph) -> Synthesizer
# 이렇게 하려면 엣지 로직이 복잡해지니, 'Synthesizer' 앞단에 'Collector'를 두거나
# 단순하게 아래처럼 구성합니다.

# 수정된 흐름 전략:
# 1. Router가 'VECTOR'면 -> VectorNode -> Synthesizer
# 2. Router가 'GRAPH'면 -> GraphNode -> Synthesizer
# 3. Router가 'BOTH'면 -> VectorNode -> GraphNode -> Synthesizer

# 이를 위해 VectorNode 뒤에 조건부 엣지를 하나 더 답니다.
def post_vector_decision(state):
    if state["category"] == "BOTH":
        return "go_graph"
    return "go_synth"

workflow.add_conditional_edges(
    "vector_search",
    post_vector_decision,
    {"go_graph": "graph_search", "go_synth": "synthesizer"}
)

workflow.add_edge("graph_search", "synthesizer")
workflow.add_edge("synthesizer", END)

# 컴파일 (앱 생성)
app = workflow.compile()

# ==========================================
# 5. 실행기
# ==========================================
if __name__ == "__main__":
    print("\n🤖 LangGraph Agent가 준비되었습니다!")
    
    # 시각화 (선택사항: 흐름도를 그림으로 출력 가능)
    print(app.get_graph().draw_ascii())

    while True:
        q = input("\n🗣️ 질문 (exit 종료): ")
        if q == "exit": break
        
        inputs = {"question": q, "context": ""}
        # 스트리밍 방식으로 실행 과정을 보여줌
        for output in app.stream(inputs):
            for key, value in output.items():
                # 현재 실행된 노드 정보 출력
                pass 
            
        # 최종 결과 출력
        print(f"\n✅ 최종 답변:\n{value['final_answer']}")