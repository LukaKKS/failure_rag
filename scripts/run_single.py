"""
단일 쿼리로 RAG 파이프라인 테스트

사용법:
    python scripts/run_single.py \
        --index_dir ./data/indices/contriever \
        --query "Where was Marie Curie born?" \
        --memory_path ./outputs/failure_memory.pkl
"""

import os
# macOS OpenMP 중복 로딩 이슈 회피
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
sys.path.insert(0, "./src")

import argparse
from pipeline.rag_pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="단일 쿼리로 RAG 파이프라인 테스트")
    parser.add_argument(
        "--index_dir",
        type=str,
        default="./data/indices/contriever",
        help="FAISS 인덱스 디렉토리"
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Where was Marie Curie born?",
        help="테스트 쿼리"
    )
    parser.add_argument(
        "--memory_path",
        type=str,
        default="./outputs/failure_memory.pkl",
        help="Failure memory 저장 경로"
    )
    parser.add_argument(
        "--failure_mode",
        type=str,
        default="hybrid",
        choices=["llm", "rule", "hybrid"],
        help="Failure identifier 모드"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="검색할 문서 수"
    )
    parser.add_argument(
        "--no_distill",
        action="store_true",
        help="Distillation 비활성화"
    )
    
    args = parser.parse_args()
    
    try:
        # Pipeline 초기화
        pipeline = RAGPipeline(
            index_dir=args.index_dir,
            memory_path=args.memory_path,
            failure_mode=args.failure_mode,
            top_k=args.top_k,
            enable_distillation=not args.no_distill
        )
        
        # 실행
        result = pipeline.run(args.query, verbose=True)
        
        # 최종 결과 출력
        print("\n" + "="*80)
        print("📝 최종 결과")
        print("="*80)
        print(f"Query: {result['query']}")
        print(f"\nAnswer: {result['answer']}")
        print(f"\nReasoning: {result['reasoning']}")
        print(f"\nRisk Score: {result['risk_score']:.3f} (Threshold: {result['threshold']:.3f})")
        print(f"Triggered: {result['triggered']}")
        
        if result['triggered']:
            print(f"\nFailure Modes: {', '.join(result.get('failure_modes', []))}")
            print(f"Failure Summary: {result.get('failure_summary', '')[:200]}...")
        
        # Memory 통계
        stats = pipeline.get_memory_stats()
        print(f"\n📊 Memory Stats:")
        print(f"   Total failures: {stats['count']}")
        if stats['count'] > 0:
            print(f"   Mean risk: {stats['mean_risk']:.3f}")
            print(f"   Std risk: {stats['std_risk']:.3f}")
            print(f"   Common modes: {', '.join(stats['common_modes'])}")
        
    except Exception as e:
        print(f"\n❌ 에러 발생: {e}")
        import traceback
        traceback.print_exc()
        print("\n확인 사항:")
        print("1. FAISS 인덱스가 생성되어 있는지 확인")
        print("   → python src/retriever/build_index.py --sample 100000")
        print("2. OpenAI API 키가 설정되어 있는지 확인")
        print("   → export OPENAI_API_KEY='sk-...'")


if __name__ == "__main__":
    main()
