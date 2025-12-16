import os
import re
import json
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from opensearchpy import OpenSearch
from neo4j import GraphDatabase

# ==========================================
# 설정
# ==========================================
VLLM_API_URL = "http://localhost:8000/v1"
VLLM_API_KEY = "EMPTY"
MODEL_NAME = "cine-analyst" 

OS_HOST = {'host': 'localhost', 'port': 9200}
NEO_URI = "bolt://localhost:7687"
NEO_AUTH = ("neo4j", "password")

class VllmMultiAgentSystem:
    def __init__(self):
        print("🚀 [System] vLLM Multi-Agent (LoRA Mode) 초기화 중...")
        
        self.os_client = OpenSearch(hosts=[OS_HOST], use_ssl=False, verify_certs=False, ssl_show_warn=False)
        self.neo_driver = GraphDatabase.driver(NEO_URI, auth=NEO_AUTH)
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = OpenAI(base_url=VLLM_API_URL, api_key=VLLM_API_KEY)
        
        print(f"✅ [System] 연결 완료. Target Model: {MODEL_NAME}\n")

    def _call_llm(self, system_prompt, user_input, max_tokens=256):
        try:
            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_input}
                ],
                temperature=0.01,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"❌ API 호출 에러: {e}")
            return "{}"

    def agent_router(self, query):
        print(f"\n🤔 [Router Agent] 질문 분석 중: '{query}'")
        prompt = """You are a query router. Classify the user's question into:
        - "VECTOR": Plot, mood, vague description, greeting.
        - "GRAPH": Facts, genres, release dates, relations.
        - "HYBRID": Complex questions needing both.
        Output only the category name."""
        
        decision = self._call_llm(prompt, query, max_tokens=10).upper()
        if "HYBRID" in decision: decision = "HYBRID"
        elif "GRAPH" in decision: decision = "GRAPH"
        else: decision = "VECTOR"
        print(f"👉 [Router Decision] {decision}")
        return decision

    def agent_cypher_gen(self, query):
        schema_info = "Node Labels: :Movie, :Genre / Relationships: (:Movie)-[:HAS_GENRE]->(:Genre)"
        prompt = f"""Generate Cypher query based on schema: {schema_info}
        Rules: Use CONTAINS, Return m.title, m.release_date, collect(g.name). Limit 3.
        Output ONLY Cypher query."""
        
        cypher = self._call_llm(prompt, query)
        cypher = re.sub(r"```cypher|```", "", cypher).strip()
        print(f"📝 [Graph Agent] 생성된 쿼리: {cypher}")
        return cypher

    def agent_vector_gen(self, query):
        prompt = "Extract search keywords from user query. Output ONLY keywords."
        search_text = self._call_llm(prompt, query)
        print(f"📝 [Vector Agent] 검색 키워드: {search_text}")
        return search_text

    def run_graph_tool(self, cypher):
        try:
            with self.neo_driver.session() as session:
                result = session.run(cypher)
                data = [r.data() for r in result]
                return f"Graph Results: {json.dumps(data, ensure_ascii=False)}"
        except Exception as e:
            return f"Graph Error: {str(e)}"

    def run_vector_tool(self, search_text):
        # 1. 임베딩
        vector = self.embedder.encode(search_text).tolist()
        
        # 2. 검색
        query = {"size": 3, "query": {"knn": {"overview_vector": {"vector": vector, "k": 3}}}}
        res = self.os_client.search(index="movies-vector-index", body=query)
        
        # ⭐️ [수정된 부분] 384차원 벡터(숫자 뭉치)는 버리고, 제목과 내용만 가져옴
        hits = []
        for h in res['hits']['hits']:
            source = h['_source']
            hits.append({
                "title": source['title'],
                "overview": source['overview']
            })
            
        # 이제 깔끔한 텍스트만 리턴됨
        return f"Vector Results: {json.dumps(hits, ensure_ascii=False)}"

    def agent_synthesizer(self, user_query, context):
        prompt = f"""You are a movie analyst. Answer based on Context in JSON.
        User Query: {user_query}
        Context: {context}
        JSON Format: {{ "answer": "...", "evidence": [...] }}"""
        return self._call_llm(prompt, "Summarize now.", max_tokens=512)

    def run(self, user_query):
        route = self.agent_router(user_query)
        context = ""
        
        if route == "GRAPH" or route == "HYBRID":
            cypher = self.agent_cypher_gen(user_query)
            context += self.run_graph_tool(cypher) + "\n"
        
        if route == "VECTOR" or route == "HYBRID":
            kwd = self.agent_vector_gen(user_query)
            context += self.run_vector_tool(kwd) + "\n"

        print(f"📦 [Context Collected] 데이터 수집 완료 ({len(context)} chars)")
        return self.agent_synthesizer(user_query, context)

if __name__ == "__main__":
    system = VllmMultiAgentSystem()
    while True:
        q = input("\n🗣️ 질문 (exit 종료): ")
        if q == "exit": break
        print(f"\n🤖 답변:\n{system.run(q)}")