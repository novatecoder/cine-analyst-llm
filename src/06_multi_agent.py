import os
import re
import json
from unsloth import FastLanguageModel
from sentence_transformers import SentenceTransformer
from opensearchpy import OpenSearch
from neo4j import GraphDatabase

# ==========================================
# 1. 설정 및 연결
# ==========================================
ADAPTER_PATH = "models/tuned_adapter"
OS_HOST = {'host': 'localhost', 'port': 9200}
NEO_URI = "bolt://localhost:7687"
NEO_AUTH = ("neo4j", "password")

class MultiAgentSystem:
    def __init__(self):
        print("🚀 [System] Multi-Agent 초기화 중...")
        
        # 1. DB 연결
        self.os_client = OpenSearch(hosts=[OS_HOST], use_ssl=False, verify_certs=False, ssl_show_warn=False)
        self.neo_driver = GraphDatabase.driver(NEO_URI, auth=NEO_AUTH)
        
        # 2. 모델 로드
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=ADAPTER_PATH,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(self.model)
        print("✅ [System] 준비 완료. 에이전트 대기 중.\n")

    def _call_llm(self, system_prompt, user_input, max_tokens=256):
        """LLM에게 작업을 시키는 공통 함수"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to("cuda")
        
        outputs = self.model.generate(
            input_ids=inputs, max_new_tokens=max_tokens, use_cache=True, temperature=0.1
        )
        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        return decoded.split("assistant\n")[-1].strip()

    # ------------------------------------------------------------------
    # 🕵️‍♂️ Agent 1: Router (작업 분류)
    # ------------------------------------------------------------------
    def agent_router(self, query):
        print(f"\n🤔 [Router Agent] 질문 분석 중: '{query}'")
        prompt = """You are a query router. Classify the user's question into one of the following categories:
        - "VECTOR": Questions about plot, mood, description, or vague memories (e.g., "movie about dreams").
        - "GRAPH": Questions about facts, genres, release dates, or specific relationships (e.g., "Action movies released in 2010").
        - "HYBRID": Complex questions needing both plot and facts.
        
        Output only the category name."""
        
        decision = self._call_llm(prompt, query, max_tokens=10).upper()
        if "HYBRID" in decision: decision = "HYBRID"
        elif "GRAPH" in decision: decision = "GRAPH"
        else: decision = "VECTOR" # 기본값
        
        print(f"👉 [Router Decision] {decision}")
        return decision

    # ------------------------------------------------------------------
    # 🕸️ Agent 2: Graph Query Generator (Cypher 작성)
    # ------------------------------------------------------------------
    def agent_cypher_gen(self, query):
        # 우리 DB 스키마 정보를 프롬프트에 넣어줘야 올바른 쿼리를 짭니다 (Schema Injection)
        schema_info = """
        Node Labels: :Movie, :Genre
        Relationships: (:Movie)-[:HAS_GENRE]->(:Genre)
        Properties: 
          - Movie: title, overview, release_date
          - Genre: name
        """
        prompt = f"""You are a Neo4j Cypher query expert.
        Generate a Cypher query to answer the user's question based on the schema below.
        
        {schema_info}
        
        Rules:
        1. Use CONTAINS for string matching (case-insensitive if possible).
        2. Return 'm.title', 'm.release_date', and 'genres' (collection of names).
        3. LIMIT results to 5.
        4. Output ONLY the Cypher query string. No markdown, no explanations.
        """
        
        cypher = self._call_llm(prompt, query)
        # 마크다운 제거 (```cypher ... ```)
        cypher = re.sub(r"```cypher|```", "", cypher).strip()
        print(f"📝 [Graph Agent] 생성된 쿼리: {cypher}")
        return cypher

    # ------------------------------------------------------------------
    # 🧪 Agent 3: Vector Query Generator (키워드 추출)
    # ------------------------------------------------------------------
    def agent_vector_gen(self, query):
        prompt = """You are a search optimization expert.
        Extract the most important semantic keywords or a descriptive sentence from the user's query for vector search.
        Remove unnecessary words like "find me", "what is", "movie about".
        Output ONLY the optimized search text."""
        
        search_text = self._call_llm(prompt, query)
        print(f"📝 [Vector Agent] 검색 키워드: {search_text}")
        return search_text

    # ------------------------------------------------------------------
    # 🛠️ Tool Executor (실제 DB 실행)
    # ------------------------------------------------------------------
    def run_graph_tool(self, cypher):
        try:
            with self.neo_driver.session() as session:
                result = session.run(cypher)
                data = [r.data() for r in result]
                return f"Graph DB Results: {json.dumps(data)}"
        except Exception as e:
            return f"Graph DB Error: {str(e)}"

    def run_vector_tool(self, search_text):
        vector = self.embedder.encode(search_text).tolist()
        query = {
            "size": 3,
            "query": {"knn": {"overview_vector": {"vector": vector, "k": 3}}}
        }
        res = self.os_client.search(index="movies-vector-index", body=query)
        hits = [h['_source'] for h in res['hits']['hits']]
        return f"Vector DB Results: {json.dumps(hits)}"

    # ------------------------------------------------------------------
    # ✍️ Agent 4: Synthesizer (최종 답변)
    # ------------------------------------------------------------------
    def agent_synthesizer(self, user_query, context):
        prompt = f"""You are an intelligent movie analyst.
        Based on the User Query and the Retrieved Context from databases, provide a final answer in JSON format.
        If the context contains an error, explain it politely.

        User Query: {user_query}
        Context: {context}
        
        Output Format (JSON):
        {{
            "answer": "Natural language answer...",
            "evidence": ["Movie 1", "Movie 2"],
            "confidence": "High/Medium/Low"
        }}
        """
        return self._call_llm(prompt, "Summarize now.")

    # ------------------------------------------------------------------
    # ▶️ Workflow Orchestration (메인 로직)
    # ------------------------------------------------------------------
    def run(self, user_query):
        # 1. Router 판단
        route = self.agent_router(user_query)
        context = ""

        # 2. 경로에 따른 에이전트 실행
        if route == "GRAPH" or route == "HYBRID":
            cypher_query = self.agent_cypher_gen(user_query)
            context += self.run_graph_tool(cypher_query) + "\n"
        
        if route == "VECTOR" or route == "HYBRID":
            search_text = self.agent_vector_gen(user_query)
            context += self.run_vector_tool(search_text) + "\n"

        print(f"📦 [Context Collected] 데이터 수집 완료 ({len(context)} chars)")

        # 3. 최종 답변 생성
        final_response = self.agent_synthesizer(user_query, context)
        return final_response

if __name__ == "__main__":
    system = MultiAgentSystem()
    
    # 테스트용 질문 리스트
    questions = [
        "Find movies about dreams and subconscious.",  # Vector가 유리
        "What movies were released after 2010?",       # Graph가 유리 (날짜 비교)
        "Tell me about action movies involving aliens." # Hybrid
    ]
    
    while True:
        q = input("\n🗣️ 질문 (exit 종료): ")
        if q == "exit": break
        
        response = system.run(q)
        print(f"\n🤖 최종 답변:\n{response}")