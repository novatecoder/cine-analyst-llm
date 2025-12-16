#!/bin/bash

echo "🚀 [1/5] 가상환경 및 pip 초기화..."
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo "⚠️  가상환경(venv)이 활성화되지 않았습니다!"
    echo "    python3.10 -m venv .venv && source .venv/bin/activate 를 먼저 실행하세요."
    exit 1
fi
# pip이 너무 구버전이면 의존성 해결을 잘 못하므로 업그레이드
pip install --upgrade pip

echo "🚀 [2/5] PyTorch 2.4.0 (CUDA 12.1) 설치 중..."
# 가장 안정적인 Golden Version 설치
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121

echo "🚀 [3/5] Unsloth 설치 중 (Auto Dependency)..."
# 제약 조건(--no-deps 등)을 제거하여 호환되는 최신 버전을 자동으로 가져오게 함
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

echo "🚀 [4/5] vLLM 설치 중..."
pip install vllm

echo "🚀 [5/5] 나머지 유틸리티 라이브러리 설치 중..."
pip install -r requirements.txt

echo "🎉 모든 설치가 완료되었습니다! (에러 메시지가 없어야 합니다)"