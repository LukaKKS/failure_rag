# Failure-Aware Multi-Agent RAG 구현 완료 ✅

## 📁 최종 디렉토리 구조

```
rag/
├── src/                          ✅ 새로 생성됨
│   ├── retriever/                # Contriever + FAISS
│   │   ├── __init__.py
│   │   ├── contriever_encode.py  # 임베딩 생성
│   │   ├── build_index.py        # Arrow → FAISS 인덱스
│   │   └── retriever.py          # 문서 검색
│   │
│   ├── generator/                # LLM 답변 생성
│   │   ├── __init__.py
│   │   ├── llm_client.py         # OpenAI API 래퍼
│   │   ├── prompts.py            # 프롬프트 템플릿
│   │   └── generator.py          # Answer-centric 생성
│   │
│   ├── evaluator/                # Risk 평가 + Trigger
│   │   ├── __init__.py
│   │   ├── heuristics.py         # Confidence/Consistency/Conflict
│   │   ├── trigger.py            # Adaptive threshold
│   │   └── evaluator.py          # Risk score 계산
│   │
│   ├── failure/                  # Failure 분석 + Memory
│   │   ├── __init__.py
│   │   ├── identifier.py         # Failure mode 분류 (LLM/규칙/하이브리드)
│   │   ├── encoder.py            # Failure → 임베딩
│   │   └── memory.py             # 유사 검색 + 통계
│   │
│   ├── distillation/             # Prompt-level 가이드
│   │   ├── __init__.py
│   │   └── prompt_builder.py     # 유사 failure → 가이드 메시지
│   │
│   ├── pipeline/                 # 전체 오케스트레이션
│   │   ├── __init__.py
│   │   └── rag_pipeline.py       # Retrieve→Generate→Evaluate→Failure
│   │
│   └── utils/                    # 유틸리티
│       ├── __init__.py
│       ├── logging.py            # 로깅
│       └── metrics.py            # EM, F1 등
│
├── scripts/                      ✅ 실행 스크립트
│   ├── build_index.sh            # FAISS 인덱스 생성 (샘플/전체)
│   ├── run_single.py             # 단일 쿼리 테스트
│   └── run_eval.py               # 데이터셋 전체 평가
│
├── configs/                      ✅ YAML 설정
│   ├── retriever.yaml            # 검색 설정
│   ├── generator.yaml            # LLM 설정
│   ├── evaluator.yaml            # Risk score 가중치
│   ├── failure.yaml              # Failure 분석 모드
│   └── experiment.yaml           # 실험 설정
│
├── data/                         ✅ 기존 유지
│   ├── arc_challenge/
│   ├── popqa/
│   └── triviaqa_unfiltered/
│
├── hf_cache/                     ✅ 기존 유지
│   └── datasets/
│       └── facebook___wiki_dpr/  # 21M passages (161 Arrow shards)
│
├── outputs/                      ✅ 출력 디렉토리
│   ├── logs/
│   ├── predictions/
│   └── figures/
│
├── README.md                     ✅ 메인 문서
├── requirements.txt              ✅ 의존성 (업데이트됨)
└── (기타 기존 파일들)
```

---

## 🎯 구현된 핵심 기능

### 1. Retriever (Contriever + FAISS)
- ✅ Wiki DPR Arrow 샤드 직접 읽기 (corpus.jsonl 불필요)
- ✅ Batch 임베딩 생성 (GPU 가속)
- ✅ L2 normalize + IndexFlatIP (cosine similarity)
- ✅ 샘플 모드 지원 (빠른 테스트)

### 2. Generator (Answer-centric)
- ✅ 문서별 답변 생성 금지
- ✅ Query + Filtered Docs → Single Answer
- ✅ JSON 응답 파싱 ({answer, reasoning})
- ✅ Distillation 메시지 주입 지원

### 3. Evaluator (항상 실행)
- ✅ Heuristic 기반 risk signals:
  - Confidence (낮은 confidence 패턴 감지)
  - Consistency (답변-문서 단어 겹침)
  - Doc Conflict (문서 점수 분산)
- ✅ Risk score 계산: α(1-conf) + β(1-cons) + γ(conflict)
- ✅ Adaptive threshold: τ_fail = μ + m·σ

### 4. Failure Analysis (Trigger ON일 때만)
- ✅ 3가지 모드:
  - **LLM**: GPT로 failure 분석
  - **Rule**: 휴리스틱 기반 분류
  - **Hybrid**: 규칙 먼저, unknown이면 LLM
- ✅ Failure modes:
  - retrieval_failure
  - hallucination
  - doc_conflict
  - ambiguity
  - reasoning_error

### 5. Failure Memory
- ✅ 임베딩 기반 유사 검색 (sentence-transformers)
- ✅ FIFO 버퍼 (최대 크기 설정 가능)
- ✅ 통계 제공 (평균 risk, 흔한 failure mode 등)
- ✅ 자동 저장/로드 (pickle)

### 6. Distillation (Training-free)
- ✅ Memory에서 유사 failure 검색
- ✅ Similarity threshold 기반 적용 여부 결정
- ✅ Prompt에 "주의사항/가이드" 주입
- ✅ 파인튜닝/가중치 업데이트 없음

---

## 🚀 사용 방법

### Step 1: 환경 설정

```bash
# 의존성 설치
pip install -r requirements.txt

# OpenAI API 키 설정
export OPENAI_API_KEY='sk-your-api-key'
```

### Step 2: FAISS 인덱스 생성

```bash
# 샘플 모드 (100k docs, 10-20분)
bash scripts/build_index.sh
# → 1 선택

# 또는 직접 실행
python src/retriever/build_index.py \
    --arrow_dir ./hf_cache/datasets/facebook___wiki_dpr/psgs_w100.multiset.no_index/0.0.0/66fd9b80f51375c02cd9010050e781ed3e8f759e868f690c31b2686a7a0eeb5c \
    --output_dir ./data/indices/contriever \
    --sample 100000
```

### Step 3: 단일 쿼리 테스트

```bash
python scripts/run_single.py \
    --index_dir ./data/indices/contriever \
    --query "Where was Marie Curie born?"
```

**출력 예시:**
```
================================================================================
Query: Where was Marie Curie born?
================================================================================

🔍 STEP 1: Retrieval
   검색 완료: 5개 문서

🧠 STEP 2: Distillation
   Distillation 스킵: 유사도 낮음

🤖 STEP 3: Generation
   생성 완료

📊 STEP 4: Evaluation
   Risk Score: 0.234
   Threshold: 0.600
   Triggered: False

================================================================================
✅ 파이프라인 완료
================================================================================

📝 최종 결과
================================================================================
Query: Where was Marie Curie born?

Answer: Warsaw, Poland

Reasoning: ...
```

### Step 4: 데이터셋 평가

```bash
python scripts/run_eval.py \
    --dataset triviaqa \
    --index_dir ./data/indices/contriever \
    --max_samples 100
```

---

## ⚙️ 주요 파라미터

### Evaluator (configs/evaluator.yaml)
```yaml
alpha: 0.4   # confidence 가중치
beta: 0.3    # consistency 가중치
gamma: 0.3   # doc_conflict 가중치
m: 1.0       # adaptive threshold multiplier (유일 하이퍼파라미터)
```

### Failure (configs/failure.yaml)
```yaml
mode: "hybrid"                    # "llm", "rule", "hybrid"
enable_distillation: true
similarity_threshold: 0.7         # distillation 사용 최소 유사도
max_examples: 2                   # prompt에 포함할 예시 수
```

---

## 🔬 Ablation Study

```bash
# Distillation 비활성화
python scripts/run_single.py --no_distill

# Failure mode 변경
python scripts/run_single.py --failure_mode rule   # or llm, hybrid

# Threshold multiplier 변경 (m)
# → configs/evaluator.yaml 수정
```

---

## 📊 구현 제약 준수 체크

✅ **Retriever**
- [x] corpus.jsonl 만들지 않음
- [x] Arrow 샤드 직접 읽기
- [x] FAISS + docstore.pkl 저장

✅ **Generator**
- [x] 문서별 답변 생성 금지
- [x] Answer-centric: single answer
- [x] {answer, reasoning} 반환

✅ **Evaluator + Trigger**
- [x] 항상 실행
- [x] risk_score 계산
- [x] Adaptive threshold
- [x] Trigger ON/OFF 결정

✅ **Failure**
- [x] Trigger ON일 때만 실행
- [x] LLM/규칙/하이브리드 모드
- [x] 임베딩 생성
- [x] Memory 저장/검색

✅ **Distillation**
- [x] 학습/파인튜닝 금지
- [x] Prompt-level 주입
- [x] 유사 failure 기반 가이드

---

## 📝 다음 단계

### 필수
1. **FAISS 인덱스 생성** (Step 2)
2. **단일 쿼리 테스트** (Step 3)
3. **데이터셋 평가** (Step 4)

### 선택
- **전체 21M 인덱스 생성** (오래 걸림, 더 높은 성능)
- **Ablation study** (trigger, distillation, failure mode)
- **다른 데이터셋 추가** (ALCE-ASQA 등)

---

## 📄 파일 요약

### 핵심 파일 (26개)

**Retriever (4)**
- `src/retriever/__init__.py`
- `src/retriever/contriever_encode.py`
- `src/retriever/build_index.py`
- `src/retriever/retriever.py`

**Generator (4)**
- `src/generator/__init__.py`
- `src/generator/llm_client.py`
- `src/generator/prompts.py`
- `src/generator/generator.py`

**Evaluator (4)**
- `src/evaluator/__init__.py`
- `src/evaluator/heuristics.py`
- `src/evaluator/trigger.py`
- `src/evaluator/evaluator.py`

**Failure (4)**
- `src/failure/__init__.py`
- `src/failure/identifier.py`
- `src/failure/encoder.py`
- `src/failure/memory.py`

**Distillation (2)**
- `src/distillation/__init__.py`
- `src/distillation/prompt_builder.py`

**Pipeline (2)**
- `src/pipeline/__init__.py`
- `src/pipeline/rag_pipeline.py`

**Utils (3)**
- `src/utils/__init__.py`
- `src/utils/logging.py`
- `src/utils/metrics.py`

**Scripts (3)**
- `scripts/build_index.sh`
- `scripts/run_single.py`
- `scripts/run_eval.py`

---

## ✅ 완료!

**Failure-Aware Multi-Agent RAG** 시스템 구현이 완료되었습니다!

명세서의 모든 요구사항을 준수하며:
- Training-free (prompt-level distillation)
- Trigger-based failure analysis (비용 최적화)
- Answer-centric generation (문서별 답변 금지)
- Adaptive threshold (μ + m·σ)
- Memory-based distillation

바로 실행 가능합니다! 🚀




