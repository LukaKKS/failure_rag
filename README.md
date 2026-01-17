# Failure-Aware Multi-Agent RAG System

Training-free RAG 시스템에 "실패 패턴 축적 및 재사용" 계층을 추가한 구현체입니다.

## 🎯 주요 특징

- **Answer-centric RAG**: 문서별 답변 생성 없이 단일 최종 답변 생성
- **Adaptive Trigger**: Risk score 기반 failure analysis 선택 실행 (비용 최적화)
- **Failure Memory**: 실패 사례를 임베딩으로 저장하고 유사 검색
- **Prompt-level Distillation**: 학습 없이 프롬프트로 가이드 주입
- **Training-free**: 파인튜닝/가중치 업데이트 없음

## 📁 프로젝트 구조

```
rag/
├── src/
│   ├── retriever/         # Contriever + FAISS 검색
│   ├── generator/         # LLM 답변 생성
│   ├── evaluator/         # Risk 평가 + Trigger
│   ├── failure/           # Failure 분석 + Memory
│   ├── distillation/      # Prompt 가이드 생성
│   ├── pipeline/          # 전체 오케스트레이션
│   └── utils/             # 로깅, 메트릭
│
├── scripts/
│   ├── build_index.sh     # FAISS 인덱스 생성
│   ├── run_single.py      # 단일 쿼리 테스트
│   └── run_eval.py        # 데이터셋 평가
│
├── configs/               # YAML 설정 파일
├── data/                  # 데이터셋
├── hf_cache/              # Hugging Face 캐시
└── outputs/               # 결과 출력
```

## 🚀 Quick Start

### 1. 환경 설정

```bash
# 의존성 설치
pip install -r requirements.txt

# OpenAI API 키 설정
export OPENAI_API_KEY='sk-your-api-key'

# (선택) Sentence transformer 모델 설치
pip install sentence-transformers
```

### 2. FAISS 인덱스 생성

```bash
# 샘플 모드 (100k documents, 빠른 테스트)
bash scripts/build_index.sh
# → 1 선택

# 또는 직접 실행
python src/retriever/build_index.py \
    --arrow_dir ./hf_cache/datasets/facebook___wiki_dpr/psgs_w100.multiset.no_index/0.0.0/66fd9b80f51375c02cd9010050e781ed3e8f759e868f690c31b2686a7a0eeb5c \
    --output_dir ./data/indices/contriever \
    --sample 100000
```

### 3. 단일 쿼리 테스트

```bash
python scripts/run_single.py \
    --index_dir ./data/indices/contriever \
    --query "Where was Marie Curie born?" \
    --memory_path ./outputs/failure_memory.pkl
```

### 4. 데이터셋 평가

```bash
python scripts/run_eval.py \
    --dataset triviaqa \
    --index_dir ./data/indices/contriever \
    --output_dir ./outputs \
    --max_samples 100
```

## 🔧 파이프라인 흐름

```
Query
  ↓
[1. Retrieve]
  → Contriever + FAISS → top-k docs
  ↓
[2. Distillation] (optional)
  → Memory에서 유사 failure 검색
  → Prompt 가이드 생성
  ↓
[3. Generate]
  → LLM: query + docs (+ guide) → answer, reasoning
  ↓
[4. Evaluate] (항상 실행)
  → Risk signals (confidence, consistency, conflict)
  → Risk score 계산
  → Trigger 결정 (adaptive threshold)
  ↓
[5. Failure Analysis] (trigger ON일 때만)
  → Failure modes 식별 (LLM or 규칙)
  → Failure summary 생성
  ↓
[6. Memory Update] (trigger ON일 때만)
  → Failure 임베딩 생성
  → Memory 버퍼에 추가
  ↓
Answer
```

## ⚙️ 설정

모든 설정은 `configs/` 디렉토리의 YAML 파일로 관리:

- `retriever.yaml`: 검색 설정 (top_k 등)
- `generator.yaml`: LLM 설정 (model, temperature 등)
- `evaluator.yaml`: Risk score 가중치, adaptive threshold
- `failure.yaml`: Failure 분석 모드, distillation 설정
- `experiment.yaml`: 실험 설정 (데이터셋, 출력 등)

## 📊 주요 파라미터

### Evaluator
- `α, β, γ`: Risk score 가중치 (confidence, consistency, conflict)
- `m`: Adaptive threshold의 표준편차 multiplier (유일한 하이퍼파라미터)

### Failure
- `mode`: "llm", "rule", "hybrid" (failure identifier)
- `similarity_threshold`: Distillation 사용 최소 유사도

## 🔬 실험 및 Ablation

### Ablation Study

```bash
# Distillation 비활성화
python scripts/run_single.py --no_distill

# Failure mode 변경
python scripts/run_single.py --failure_mode rule  # or llm, hybrid

# Threshold multiplier 변경 (config 수정 필요)
```

## 📝 구현 제약

1. **No corpus.jsonl**: Arrow 샤드 직접 읽기
2. **Answer-centric**: 문서별 답변 생성 금지
3. **Training-free**: 파인튜닝/가중치 업데이트 금지
4. **Trigger-based**: 비용 절감을 위한 선택적 failure 분석

## 🛠 개발

### 새로운 데이터셋 추가

`scripts/run_eval.py`의 `load_dataset()` 함수 수정

### 새로운 Failure Mode 추가

`src/failure/identifier.py`의 `identify_rule()` 함수 수정

### 새로운 Risk Signal 추가

`src/evaluator/heuristics.py`에 함수 추가

## 📄 라이센스

MIT License

## 🙏 Acknowledgments

- Wiki DPR: Facebook Research
- Contriever: Facebook Research  
- OpenAI GPT: OpenAI
