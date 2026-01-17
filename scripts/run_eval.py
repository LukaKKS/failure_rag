"""
데이터셋 전체 평가 스크립트

사용법:
    python scripts/run_eval.py \
        --dataset triviaqa \
        --index_dir ./data/indices/contriever \
        --output_dir ./outputs
"""

import sys
sys.path.insert(0, "./src")

import argparse
import json
from pathlib import Path
from tqdm import tqdm
from datasets import load_from_disk
from pipeline.rag_pipeline import RAGPipeline
from utils.metrics import multi_answer_exact_match, multi_answer_f1


def load_dataset(dataset_name: str, dataset_path: str, split: str = "validation"):
    """데이터셋 로드."""
    print(f"📂 데이터셋 로드 중: {dataset_name} ({split})")
    
    if dataset_name == "triviaqa":
        # TriviaQA는 이미 다운로드되어 있음
        from datasets import load_dataset
        ds = load_dataset("mandarjoshi/trivia_qa", "unfiltered", split=split)
    elif dataset_name == "popqa":
        from datasets import load_dataset
        ds = load_dataset("akariasai/PopQA", split="test")
    else:
        # 로컬 경로에서 로드
        ds = load_from_disk(dataset_path)
    
    print(f"   샘플 수: {len(ds)}")
    return ds


def main():
    parser = argparse.ArgumentParser(description="데이터셋 전체 평가")
    parser.add_argument("--dataset", type=str, default="triviaqa", help="데이터셋 이름")
    parser.add_argument("--dataset_path", type=str, default=None, help="데이터셋 경로 (로컬)")
    parser.add_argument("--split", type=str, default="validation", help="데이터셋 split")
    parser.add_argument("--index_dir", type=str, required=True, help="FAISS 인덱스 디렉토리")
    parser.add_argument("--output_dir", type=str, default="./outputs", help="출력 디렉토리")
    parser.add_argument("--max_samples", type=int, default=None, help="최대 샘플 수")
    parser.add_argument("--memory_path", type=str, default="./outputs/failure_memory.pkl")
    parser.add_argument("--failure_mode", type=str, default="hybrid")
    
    args = parser.parse_args()
    
    # 출력 디렉토리 생성
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 데이터셋 로드
    dataset = load_dataset(args.dataset, args.dataset_path, args.split)
    
    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    
    # Pipeline 초기화
    print("\n🔧 Pipeline 초기화...")
    pipeline = RAGPipeline(
        index_dir=args.index_dir,
        memory_path=args.memory_path,
        failure_mode=args.failure_mode
    )
    
    # 평가
    print(f"\n🚀 평가 시작 ({len(dataset)} 샘플)...\n")
    
    results = []
    em_scores = []
    f1_scores = []
    trigger_count = 0
    
    for i, example in enumerate(tqdm(dataset, desc="Evaluating")):
        # Query 추출 (데이터셋마다 다름)
        if args.dataset == "triviaqa":
            query = example["question"]
            answers = example["answer"]["aliases"]
        elif args.dataset == "popqa":
            query = example["question"]
            answers = example["possible_answers"]
        else:
            query = example.get("question", "")
            answers = example.get("answers", [])
        
        # Pipeline 실행
        try:
            output = pipeline.run(query, verbose=False)
            
            # Metric 계산
            em = multi_answer_exact_match(output["answer"], answers)
            f1 = multi_answer_f1(output["answer"], answers)
            
            em_scores.append(em)
            f1_scores.append(f1)
            
            if output["triggered"]:
                trigger_count += 1
            
            # 결과 저장
            results.append({
                "id": i,
                "query": query,
                "ground_truth": answers,
                "prediction": output["answer"],
                "reasoning": output["reasoning"],
                "em": em,
                "f1": f1,
                "risk_score": output["risk_score"],
                "triggered": output["triggered"],
                "failure_modes": output.get("failure_modes", [])
            })
            
        except Exception as e:
            print(f"\n⚠️  샘플 {i} 에러: {e}")
            continue
    
    # 최종 메트릭
    avg_em = sum(em_scores) / len(em_scores) if em_scores else 0.0
    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    trigger_rate = trigger_count / len(results) if results else 0.0
    
    print("\n" + "="*80)
    print("📊 최종 결과")
    print("="*80)
    print(f"Exact Match: {avg_em:.4f}")
    print(f"F1 Score: {avg_f1:.4f}")
    print(f"Trigger Rate: {trigger_rate:.2%} ({trigger_count}/{len(results)})")
    
    # Memory 통계
    stats = pipeline.get_memory_stats()
    print(f"\n💾 Failure Memory:")
    print(f"   Total: {stats['count']}")
    if stats['count'] > 0:
        print(f"   Mean Risk: {stats['mean_risk']:.3f}")
        print(f"   Common Modes: {', '.join(stats['common_modes'])}")
    
    # 결과 저장
    results_file = output_path / f"predictions_{args.dataset}.json"
    with open(results_file, "w") as f:
        json.dump({
            "dataset": args.dataset,
            "metrics": {
                "em": avg_em,
                "f1": avg_f1,
                "trigger_rate": trigger_rate
            },
            "results": results
        }, f, indent=2)
    
    print(f"\n✅ 결과 저장: {results_file}")


if __name__ == "__main__":
    main()




