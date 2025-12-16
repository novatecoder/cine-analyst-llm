import os
import pandas as pd
from huggingface_hub import snapshot_download
import requests
import io

# ==========================================
# 설정 (Configuration)
# ==========================================
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_DIR = "./models/Qwen2.5-1.5B-Instruct"

DATA_DIR = "./data/raw"
DATA_FILE = os.path.join(DATA_DIR, "tmdb_5000_movies.csv")

# 사용자님이 찾으신 확실한 주소 (Raw URL로 변환됨)
# 원본: https://github.com/CTopham/TophamRepo/blob/master/Movie%20Project/Resources/tmdb_5000_movies.csv
TARGET_URL = "https://raw.githubusercontent.com/CTopham/TophamRepo/master/Movie%20Project/Resources/tmdb_5000_movies.csv"

def download_model():
    print(f"🚀 [1/2] 모델 다운로드 시작: {MODEL_ID}")
    try:
        if not os.path.exists(MODEL_DIR):
            snapshot_download(
                repo_id=MODEL_ID,
                local_dir=MODEL_DIR,
                local_dir_use_symlinks=False,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot"]
            )
            print("✅ 모델 다운로드 완료!")
        else:
            print("✅ 모델이 이미 존재합니다. 패스~")
    except Exception as e:
        print(f"⚠️ 모델 다운로드 중 경고: {e}")

def download_data():
    print(f"🚀 [2/2] 데이터 다운로드 시작...")
    
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    try:
        print(f"   Downloading from: {TARGET_URL}")
        # requests로 데이터를 가져와서 바로 데이터프레임으로 변환
        response = requests.get(TARGET_URL)
        response.raise_for_status() # 404 등 에러 체크
        
        # 바이너리 컨텐츠를 텍스트로 디코딩하여 CSV 읽기
        df = pd.read_csv(io.StringIO(response.content.decode('utf-8')))
        
        # 저장
        df.to_csv(DATA_FILE, index=False)
        print(f"✅ 다운로드 성공!")
        print(f"   - 파일 위치: {DATA_FILE}")
        print(f"   - 데이터 개수: {len(df)}개")
        
    except Exception as e:
        print(f"❌ 다운로드 실패: {e}")
        print("   수동으로 파일을 다운받아 data/raw/tmdb_5000_movies.csv 위치에 넣어주세요.")

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("data/raw", exist_ok=True)
    
    download_model()
    download_data()
    print("\n🎉 준비 완료! 이제 다음 단계(02_preprocess.py)로 넘어가세요.")