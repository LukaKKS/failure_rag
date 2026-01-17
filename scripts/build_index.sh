#!/bin/bash

# FAISS 인덱스 생성 스크립트

# 기본 경로
ARROW_DIR="./hf_cache/datasets/facebook___wiki_dpr/psgs_w100.multiset.no_index/0.0.0/66fd9b80f51375c02cd9010050e781ed3e8f759e868f690c31b2686a7a0eeb5c"
OUTPUT_DIR="./data/indices/contriever"

# 샘플 모드 (빠른 테스트용)
echo "=============================="
echo "FAISS 인덱스 생성"
echo "=============================="
echo ""
echo "옵션:"
echo "1) 샘플 모드 (100k documents, 빠름)"
echo "2) 전체 모드 (21M documents, 오래 걸림)"
echo ""
read -p "선택 (1 or 2): " choice

if [ "$choice" == "1" ]; then
    echo ""
    echo "샘플 모드 실행 중..."
    python src/retriever/build_index.py \
        --arrow_dir "$ARROW_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --sample 100000 \
        --batch_size 32
elif [ "$choice" == "2" ]; then
    echo ""
    echo "전체 모드 실행 중 (시간이 오래 걸립니다)..."
    python src/retriever/build_index.py \
        --arrow_dir "$ARROW_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --batch_size 64
else
    echo "잘못된 선택입니다."
    exit 1
fi

echo ""
echo "✅ 완료!"




