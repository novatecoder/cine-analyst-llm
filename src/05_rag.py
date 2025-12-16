import os
from unsloth import FastLanguageModel
from sentence_transformers import SentenceTransformer
from opensearchpy import OpenSearch
from neo4j import GraphDatabase
import torch

# ==========================================
# 1. 설정 (Configuration)
# ==========================================
ADAPTER_PATH = "models/tuned_adapter" # 우리가 학습시킨 모델
OS_HOST = {'host': 'localhost', 'port': 9200}
NEO_URI = "bolt://localhost:7687"
NEO_AUTH = ("neo4j", "password")

class MovieRAGAgent:
    def __init__(self):
        print("🚀 [1/4] 임베딩 모델 로드 중...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        print("🚀 [2/4] DB 연결 중 (OpenSearch + Neo4j)...")
        self.os_client = OpenSearch(hosts=[OS_HOST], use_ssl=False, verify_certs=False, ssl_show_warn=False)
        self.neo_driver = GraphDatabase.driver(NEO_URI, auth=NEO_AUTH)
        
        print("🚀 [3/4] Fine-tuned LLM 로드 중 (4-bit)...")
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=ADAPTER_PATH,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(self.model) # 추론 최적화
        print("✅ 시스템 준비 완료!\n")

    def retrieve_vector(self, query, k=2):
        """OpenSearch: 줄거리/분위기 기반 유사도 검색"""
        query_vector = self.embedder.encode(query).tolist()
        body = {
            "size": k,
            "query": {
                "knn": {
                    "overview_vector": {"vector": query_vector, "k": k}
                }
            }
        }
        response = self.os_client.search(index="movies-vector-index", body=body)
        results = []
        for hit in response['hits']['hits']:
            source = hit['_source']
            results.append(f"[Plot]: {source['title']} - {source['overview']}")
        return "\n".join(results)

    def retrieve_graph(self, query):
        """Neo4j: 키워드(제목/배우) 기반 관계 검색"""
        # 간단한 로직: 질문에 포함된 단어가 영화 제목이나 장르에 있는지 확인
        cypher_query = """
        MATCH (m:Movie)
        WHERE m.title CONTAINS $keyword OR m.overview CONTAINS $keyword
        OPTIONAL MATCH (m)-[:HAS_GENRE]->(g:Genre)
        RETURN m.title as title, collect(g.name) as genres, m.release_date as date
        LIMIT 3
        """
        
        results = []
        # 질문을 단어 단위로 쪼개서 검색 (실무에선 NER 모델 사용)
        keywords = query.split()
        significant_keywords = [w for w in keywords if len(w) > 4] # 짧은 단어 제외
        
        if not significant_keywords:
            return "No specific graph knowledge found."

        with self.neo_driver.session() as session:
            for kw in significant_keywords:
                records = session.run(cypher_query, keyword=kw)
                for record in records:
                    genres = ", ".join(record['genres'])
                    results.append(f"[Fact]: {record['title']} ({record['date']}) is {genres} movie.")
        
        return "\n".join(list(set(results))) # 중복 제거

    def generate_answer(self, query):
        # 1. 정보 검색 (Retrieval)
        vector_context = self.retrieve_vector(query)
        graph_context = self.retrieve_graph(query)
        
        print(f"\n🔍 [Retrieved Context]")
        print(f"--- Vector (Semantics) ---\n{vector_context[:200]}...")
        print(f"--- Graph (Facts) ---\n{graph_context}...")

        # 2. 프롬프트 구성 (Augmentation)
        # 학습시켰던 JSON 포맷을 유도하는 프롬프트 사용
        prompt = f"""You are a movie analyst. Use the context below to answer the user's question in JSON format.

### Context:
{vector_context}
{graph_context}

### User Question:
{query}

### Response (JSON):
"""
        
        # 3. 답변 생성 (Generation)
        messages = [
            {"role": "user", "content": prompt}
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda")

        outputs = self.model.generate(
            input_ids=inputs, 
            max_new_tokens=256, 
            use_cache=True,
            temperature=0.1 # 사실 기반 답변이므로 온도를 낮춤
        )
        
        response = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        # 프롬프트 부분 자르고 답변만 추출
        final_answer = response.split("assistant\n")[-1].strip()
        return final_answer

if __name__ == "__main__":
    agent = MovieRAGAgent()
    
    while True:
        user_input = input("\n🗣️ 질문을 입력하세요 (exit 종료): ")
        if user_input.lower() == "exit":
            break
        
        answer = agent.generate_answer(user_input)
        print(f"\n🤖 Agent Answer:\n{answer}")