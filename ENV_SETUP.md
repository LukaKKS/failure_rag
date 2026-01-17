# 🔐 환경 변수 설정 가이드

## OpenAI API Key 설정

### 방법 1: .env 파일 사용 (권장)

프로젝트 루트에 `.env` 파일 생성:

```bash
echo "OPENAI_API_KEY=your-api-key-here" > .env
```

`.env` 파일은 `.gitignore`에 추가되어 있어 Git에 커밋되지 않습니다.

### 방법 2: 환경변수 직접 설정

터미널에서:

```bash
export OPENAI_API_KEY=your-api-key-here
```

이 방법은 터미널 세션이 종료되면 사라집니다.

### 확인

```bash
# 환경변수 확인
echo $OPENAI_API_KEY
```

## 코드에서 자동 로드

`src/generator/llm_client.py`는 자동으로 `.env` 파일을 로드합니다:

```python
from dotenv import load_dotenv
load_dotenv()  # .env 파일에서 환경변수 로드

api_key = os.getenv("OPENAI_API_KEY")
```

## 보안 주의사항

⚠️ **절대로 API 키를 Git에 커밋하지 마세요!**

- `.env` 파일은 `.gitignore`에 포함되어 있습니다
- 코드에 직접 하드코딩하지 마세요
- 공개 저장소에 올리기 전 반드시 확인하세요
