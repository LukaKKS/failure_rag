#!/bin/bash

# .env 파일 생성 스크립트
# 사용법: ./create_env.sh

read -p "OpenAI API Key를 입력하세요: " API_KEY

cat > .env << EOF
OPENAI_API_KEY=$API_KEY
EOF

echo "✅ .env 파일이 생성되었습니다!"
echo ""
echo "내용 확인:"
cat .env
