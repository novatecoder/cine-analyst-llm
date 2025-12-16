import pandas as pd
import json
import os
import random

# 설정
INPUT_FILE = "./data/raw/tmdb_5000_movies.csv"
OUTPUT_FILE = "./data/processed/train_dataset.jsonl"
SYSTEM_PROMPT = """You are an expert movie analyst. 
Analyze the movie details provided and output the response in a strict JSON format containing:
- "summary": A concise one-sentence summary.
- "keywords": A list of 3 key themes.
- "recommendation_reason": Why someone should watch this."""

def create_dataset():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ 데이터 파일이 없습니다: {INPUT_FILE}")
        print("   python src/01_setup.py 를 먼저 실행하세요.")
        return

    df = pd.read_csv(INPUT_FILE)
    # 데이터가 너무 많으면 테스트용으로 500개만 샘플링
    df = df.sample(n=min(len(df), 1000), random_state=42)
    
    formatted_data = []
    
    print("⚙️ 데이터 변환 중...")
    for _, row in df.iterrows():
        title = row.get('title', '')
        overview = row.get('overview', '')
        genres = row.get('genres', '')
        
        # 정보가 너무 부실하면 스킵
        if pd.isna(overview) or len(str(overview)) < 10:
            continue

        # 1. User Input 구성
        user_text = f"Title: {title}\nGenres: {genres}\nOverview: {overview}"

        # 2. AI Output (정답) 구성 - 실제 학습에선 GPT-4 등으로 생성하지만, 
        # 여기선 '파이프라인 구축'이 목표이므로 Rule-based로 가상의 정답을 만듭니다.
        output_json = {
            "summary": f"{title} represents a story regarding {str(overview)[:30]}...",
            "keywords": [str(genres).split(' ')[0] if genres else "Movie", "Drama", "Story"],
            "recommendation_reason": "It offers a compelling narrative structure."
        }
        
        # 3. Chat Template (Alpaca/ShareGPT 스타일)
        entry = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": json.dumps(output_json, ensure_ascii=False)}
            ]
        }
        formatted_data.append(entry)

    # 저장
    if not os.path.exists(os.path.dirname(OUTPUT_FILE)):
        os.makedirs(os.path.dirname(OUTPUT_FILE))

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for item in formatted_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"✅ 학습용 데이터셋 생성 완료: {OUTPUT_FILE}")
    print(f"   - 샘플 개수: {len(formatted_data)}")

if __name__ == "__main__":
    create_dataset()