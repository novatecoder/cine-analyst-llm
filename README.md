# 🎬 Cine-Insight: Advanced Multi-Agent RAG PoC

![Python](https://img.shields.io/badge/Python-3.10%7C3.11-blue)
![Model](https://img.shields.io/badge/Model-Qwen2.5--1.5B-violet)
![Serving](https://img.shields.io/badge/Serving-vLLM%20(Multi--LoRA)-orange)
![Orchestration](https://img.shields.io/badge/Orchestration-LangGraph-blue)
![RAG](https://img.shields.io/badge/RAG-Hybrid%20(Vector%2BGraph)-red)

**Cine-Insight**는 영화 데이터를 활용하여 **엔터프라이즈급 AI 아키텍처(Multi-LoRA Serving, Agentic RAG, Hybrid Knowledge)**를 검증하기 위한 PoC(Proof of Concept) 프로젝트입니다.

단일 GPU에서 다수의 페르소나를 효율적으로 서빙하는 **Multi-LoRA** 기술과, 복잡한 비즈니스 로직을 스스로 수행하는 **LangGraph 기반 자율 에이전트**를 구현했습니다.

## 📌 Key Features

* **Flexible Architecture (Local vs Server)**
    * **Standalone Mode:** 개발 및 테스트를 위해 Python 프로세스 내에서 모델을 직접 로드하여 실행.
    * **Client-Server Mode:** vLLM을 이용해 모델을 서빙하고, 에이전트는 API로 통신하는 MSA 구조.
* **Hybrid RAG Architecture**
    * **Vector Search (OpenSearch):** 비정형 텍스트(줄거리, 뉴스)의 의미론적 검색.
    * **Graph Search (Neo4j):** 관계형 데이터(감독, 배우, 장르)의 사실 기반 복합 추론.
* **Agentic Orchestration (LangGraph)**
    * **Router Agent:** 사용자 질문을 분석하여 검색 경로(Vector/Graph/Both)를 동적으로 결정.
    * **Text-to-Cypher:** LLM이 DB 스키마를 이해하고 Cypher 쿼리를 스스로 작성하여 조회.
    * **State Management:** 에이전트 간 공유 메모리(`AgentState`)를 통한 Context 관리.

## 📂 Directory Structure

```bash
cine-analyst-llm/
├── data/
│   ├── raw/               # TMDB 5000 CSV
│   └── processed/         # Training JSONL
├── models/
│   ├── Qwen2.5-1.5B/      # Base Model
│   └── tuned_adapter/     # Fine-tuned LoRA Adapter
├── src/
│   ├── 01_setup.py        # Environment Setup
│   ├── 02_preprocess.py   # Data Preprocessing
│   ├── 03_train.py        # Fine-tuning (Unsloth)
│   ├── 04_ingest.py       # DB Ingestion (Vector + Graph)
│   # --- [Option A] Local Standalone Mode ---
│   ├── 05_rag.py          # Basic RAG (Local Execution)
│   ├── 06_multi_agent.py  # Manual Agent (Local Execution)
│   ├── 07_langgraph_agent.py # ✨ LangGraph Agent (Local Execution)
│   # --- [Option B] vLLM Client-Server Mode ---
│   ├── 08_vllm_multi_agent.py    # Manual Agent Client (Requires vLLM)
│   └── 09_vllm_langgraph_agent.py # ✨ LangGraph Agent Client (Requires vLLM)
├── install_env.sh         # Auto Environment Installer
├── docker-compose.yml     # DB Infrastructure
├── requirements.txt       # Dependencies
└── README.md

```

##🚀 Getting Started###1. Environment Setup의존성 충돌 방지를 위해 검증된 스크립트로 환경을 구성합니다.

```bash
# 프로젝트 클론 및 설치
git clone [https://github.com/your-username/cine-analyst-llm.git](https://github.com/your-username/cine-analyst-llm.git)
cd cine-analyst-llm
chmod +x install_env.sh
./install_env.sh

```

###2. Data Preparation & Fine-tuning데이터를 준비하고, SLLM에 "분석가 페르소나"를 입히기 위해 학습을 진행합니다.

```bash
# 1. 데이터 다운로드 & 전처리
python src/01_setup.py
python src/02_preprocess.py

# 2. 파인튜닝 (Unsloth QLoRA)
python src/03_train.py

```

###3. Infrastructure & IngestionDB 컨테이너를 실행하고 데이터를 적재합니다.

```bash
# DB 실행 (OpenSearch + Neo4j)
docker-compose up -d

# 데이터 적재
python src/04_ingest.py

```

---

###4. Run Agents (Choose Mode)환경에 따라 두 가지 실행 모드 중 하나를 선택하여 에이전트를 테스트할 수 있습니다.

####👉 Option A: Local Standalone Mode (간편 실행)별도의 서버 구동 없이, Python 코드 내에서 모델을 직접 로드하여 실행합니다. (테스트용)

* **05_rag.py**: 기본적인 Hybrid RAG 테스트
* **06_multi_agent.py**: 수동으로 구현한 멀티 에이전트
* **07_langgraph_agent.py**: LangGraph 기반의 상태 관리 에이전트 ✨

```bash
# 예시: LangGraph 에이전트 바로 실행
python src/07_langgraph_agent.py

```

####👉 Option B: vLLM Client-Server Mode (프로덕션 권장) ⭐️**Multi-LoRA** 기능을 사용하여 vLLM 서버를 띄우고, 에이전트는 API 클라이언트로 동작합니다. **(08번, 09번 실행용)**

**Terminal 1 (Server): vLLM 실행**

```bash
# 메모리 최적화 옵션(0.6, enforce-eager) 적용하여 서버 실행
python -m vllm.entrypoints.openai.api_server \
  --model models/Qwen2.5-1.5B-Instruct \
  --served-model-name qwen-base \
  --enable-lora \
  --lora-modules cine-analyst=models/tuned_adapter \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.6 \
  --enforce-eager \
  --port 8000

```

**Terminal 2 (Client): 에이전트 실행**

```bash
# LangGraph 기반 에이전트 클라이언트 실행
python src/09_vllm_langgraph_agent.py

```

---

##📊 Architecture Flow (LangGraph)사용자의 질문은 **Router**에 의해 최적의 경로로 분기되며, 각 전문 에이전트가 수집한 정보는 **Synthesizer**에 의해 최종 답변으로 통합됩니다.

```mermaid
graph TD
    User[User Question] --> Router{Router Agent}
    
    subgraph "Agent Workflow"
        Router -->|Context| Vector[Vector Search Node]
        Router -->|Fact| Graph[Graph Search Node]
        Router -->|Complex| Both[Hybrid Path]
        
        Vector & Graph --> Synthesizer[Synthesizer Node]
    end
    
    subgraph "Knowledge Base"
        Vector <--> OpenSearch[(OpenSearch)]
        Graph <--> Neo4j[(Neo4j)]
    end
    
    Synthesizer --> Final[Final JSON Answer]

```

##📝 Usage Example**User Input:**

> "Find action movies released after 2012 involving aliens."

**Agent Log:**

```text
🚦 [Router] 질문 분석: Action movies released after 2012 involving aliens.
   👉 결정된 경로: BOTH

📘 [Vector Agent] OpenSearch 검색...
   -> Found plot: "The Avengers...", "Men in Black 3..."
   
🕸️ [Graph Agent] Neo4j Cypher 실행...
   -> Found facts: Genre: Action, Sci-Fi / Released: 2012

✅ [Synthesizer] 최종 답변:
{
  "answer": "The Avengers (2012) and Men in Black 3 are action movies featuring aliens...",
  "evidence": ["The Avengers", "Men in Black 3"]
}

```

##📜 LicenseThis project is licensed under the MIT License.

```