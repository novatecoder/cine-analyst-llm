import os
import pandas as pd
import json
from sentence_transformers import SentenceTransformer
from opensearchpy import OpenSearch, helpers
from neo4j import GraphDatabase
from tqdm import tqdm

# ==========================================
# 설정 (Configuration)
# ==========================================
DATA_FILE = "./data/raw/tmdb_5000_movies.csv"

# OpenSearch 설정
OS_HOST = "localhost"
OS_PORT = 9200
INDEX_NAME = "movies-vector-index"

# Neo4j 설정
NEO_URI = "bolt://localhost:7687"
NEO_AUTH = ("neo4j", "password") # docker-compose에서 설정한 비번

# 임베딩 모델 (가볍고 빠른 모델 사용)
print("📥 임베딩 모델 로드 중...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

def ingest_opensearch(df):
    print(f"\n🚀 [1/2] OpenSearch(Vector DB) 적재 시작...")
    
    # 1. 클라이언트 연결
    client = OpenSearch(
        hosts=[{'host': OS_HOST, 'port': OS_PORT}],
        http_compress=True,
        use_ssl=False,
        verify_certs=False,
        ssl_show_warn=False
    )
    
    # 2. 인덱스 생성
    index_body = {
        "settings": {"index": {"knn": True}},
        "mappings": {
            "properties": {
                "title": {"type": "text"},
                "overview": {"type": "text"},
                "overview_vector": {
                    "type": "knn_vector",
                    "dimension": 384,
                    "method": {"name": "hnsw", "engine": "nmslib"}
                }
            }
        }
    }
    
    if not client.indices.exists(index=INDEX_NAME):
        client.indices.create(index=INDEX_NAME, body=index_body)
        print(f"   ✅ 인덱스 생성 완료: {INDEX_NAME}")
    
    # 3. 데이터 적재
    requests = []
    print("   vectors 임베딩 생성 중...")
    
    target_df = df.head(500).copy()
    target_df = target_df.dropna(subset=['overview'])
    
    for _, row in tqdm(target_df.iterrows(), total=len(target_df)):
        vector = embedder.encode(row['overview']).tolist()
        doc = {
            "_index": INDEX_NAME,
            "_source": {
                "title": row['title'],
                "overview": row['overview'],
                "overview_vector": vector
            }
        }
        requests.append(doc)
        
    helpers.bulk(client, requests)
    print(f"   ✅ OpenSearch 적재 완료: {len(requests)}건")

def ingest_neo4j(df):
    print(f"\n🚀 [2/2] Neo4j(Graph DB) 적재 시작...")
    
    driver = GraphDatabase.driver(NEO_URI, auth=NEO_AUTH)
    
    target_df = df.head(500).copy()
    target_df = target_df.dropna(subset=['title'])

    # 쿼리 정의
    query_create_movie = """
    MERGE (m:Movie {title: $title})
    SET m.overview = $overview, m.release_date = $release_date
    """
    
    query_create_genre = """
    MERGE (g:Genre {name: $genre_name})
    """
    
    query_relate_genre = """
    MATCH (m:Movie {title: $title})
    MATCH (g:Genre {name: $genre_name})
    MERGE (m)-[:HAS_GENRE]->(g)
    """

    with driver.session() as session:
        # ⭐️ [수정된 부분] Neo4j 5.x 문법에 맞게 IF NOT EXISTS 위치 변경 및 이름 부여
        try:
            session.run("CREATE CONSTRAINT movie_title_uniq IF NOT EXISTS FOR (m:Movie) REQUIRE m.title IS UNIQUE")
            session.run("CREATE CONSTRAINT genre_name_uniq IF NOT EXISTS FOR (g:Genre) REQUIRE g.name IS UNIQUE")
            print("   Constraint 생성(또는 확인) 완료")
        except Exception as e:
            print(f"   ⚠️ Constraint 생성 중 경고 (이미 존재하면 무시): {e}")

        print("   Graph 노드 및 관계 생성 중...")
        for _, row in tqdm(target_df.iterrows(), total=len(target_df)):
            title = row['title']
            overview = str(row['overview'])
            release_date = str(row['release_date'])
            
            session.run(query_create_movie, title=title, overview=overview, release_date=release_date)
            
            try:
                genres = json.loads(row['genres'])
                for g in genres:
                    g_name = g['name']
                    session.run(query_create_genre, genre_name=g_name)
                    session.run(query_relate_genre, title=title, genre_name=g_name)
            except:
                pass

    driver.close()
    print("   ✅ Neo4j 적재 완료")

if __name__ == "__main__":
    if not os.path.exists(DATA_FILE):
        print("❌ 데이터 파일이 없습니다.")
        exit()
        
    df = pd.read_csv(DATA_FILE)
    
    try:
        ingest_opensearch(df)
    except Exception as e:
        print(f"❌ OpenSearch 적재 실패: {e}")

    try:
        ingest_neo4j(df)
    except Exception as e:
        print(f"❌ Neo4j 적재 실패: {e}")