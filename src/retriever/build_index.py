"""
FAISS 인덱스 생성 스크립트

Wiki DPR Arrow 샤드를 읽어 Contriever 임베딩을 생성하고 FAISS 인덱스로 저장합니다.

사용법:
    # 샘플 모드 (100k documents, 빠른 테스트)
    python build_faiss_index.py --sample 100000 --output_dir ./faiss_index_sample
    
    # 전체 모드 (21M documents, 오래 걸림)
    python build_faiss_index.py --output_dir ./faiss_index_full
"""

from __future__ import annotations

import glob
import argparse
from pathlib import Path
from typing import List, Dict
import pyarrow.ipc as ipc
from tqdm import tqdm
import json
import os
import sys

# 스크립트 단독 실행 시 import 경로 보장
CURRENT_DIR = os.path.dirname(__file__)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)



MODEL_ID = "facebook/contriever-msmarco"


def mean_pooling(token_embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Attention mask를 적용한 mean pooling."""
    token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
    return token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]


def load_arrow_shards(arrow_dir: str) -> List[str]:
    """Arrow 샤드 파일 경로 리스트 반환."""
    pattern = f"{arrow_dir}/**/wiki_dpr-train-*.arrow"
    files = sorted(glob.glob(pattern, recursive=True))
    print(f"📂 {len(files)}개 Arrow 샤드 발견")
    return files


def iter_documents_from_shard(shard_path: str):
    """Arrow 샤드에서 문서를 배치 단위로 스트리밍."""
    with open(shard_path, "rb") as f:
        reader = ipc.open_stream(f)
        for batch in reader:
            yield batch


def encode_batch(
    texts: List[str],
    tokenizer,
    model,
    device: str,
    batch_size: int = 32
) -> np.ndarray:
    """배치 단위로 임베딩 생성."""
    import numpy as np
    import torch

    all_embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        embeddings = mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        embeddings = embeddings.cpu().numpy()
        all_embeddings.append(embeddings)
    
    return np.vstack(all_embeddings)


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """L2 normalize (cosine similarity를 위한)."""
    import numpy as np

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / (norms + 1e-8)


def rebuild_index_from_docstore(
    docstore_path: Path,
    output_path: Path,
    progress_path: Path,
    tokenizer,
    model,
    device: str,
    batch_size: int,
    save_every: int
):
    """docstore.jsonl로부터 FAISS 인덱스를 재구성 (중간 저장 + 재개 지원)."""
    import faiss

    if not docstore_path.exists():
        raise FileNotFoundError(f"docstore를 찾을 수 없습니다: {docstore_path}")

    index = None
    docs_processed = 0
    skip_count = 0
    texts = []
    index_path = output_path / "index.faiss"

    # 기존 진행상황 로드 (재개 모드)
    if index_path.exists() and progress_path.exists():
        try:
            index = faiss.read_index(str(index_path))
            with open(progress_path, "r", encoding="utf-8") as f:
                progress = json.load(f)
                skip_count = progress.get("docs_processed", 0)
            docs_processed = skip_count
            print(f"✅ 기존 인덱스 로드: {index_path}")
            print(f"   - 인덱스 문서 수: {index.ntotal:,}")
            print(f"   - 스킵할 문서 수: {skip_count:,}")
        except Exception as e:
            print(f"⚠️ 기존 인덱스 로드 실패, 처음부터 시작: {e}")
            index = None
            docs_processed = 0
            skip_count = 0

    print("♻️ docstore 기반 인덱스 재구성 시작...")
    
    # 전체 문서 수 계산 (tqdm용)
    total_docs = sum(1 for _ in open(docstore_path, "r", encoding="utf-8"))
    
    # 다음 저장 지점 계산
    last_saved = (docs_processed // save_every) * save_every
    next_save_point = last_saved + save_every
    
    line_count = 0
    with open(docstore_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total_docs, desc="Docstore Rebuild"):
            line_count += 1
            
            # 이미 처리된 문서는 스킵
            if line_count <= skip_count:
                continue
            
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            title = doc.get("title") or ""
            text = doc.get("text") or ""
            full_text = f"{title}\n{text}" if title else text
            texts.append(full_text)
            docs_processed += 1

            if len(texts) >= batch_size:
                embeddings = encode_batch(texts, tokenizer, model, device, batch_size).astype("float32")
                embeddings = normalize_embeddings(embeddings)
                if index is None:
                    dim = embeddings.shape[1]
                    index = faiss.IndexFlatIP(dim)
                index.add(embeddings)
                texts = []

                # save_every 단위로 저장 (배치와 무관하게)
                if docs_processed >= next_save_point:
                    faiss.write_index(index, str(index_path))
                    with open(progress_path, "w", encoding="utf-8") as pf:
                        json.dump({"docs_processed": docs_processed}, pf)
                    print(f"  ✅ 재구성 중간 저장: {docs_processed:,} documents")
                    next_save_point += save_every

    if texts:
        embeddings = encode_batch(texts, tokenizer, model, device, batch_size).astype("float32")
        embeddings = normalize_embeddings(embeddings)
        if index is None:
            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        # 마지막 배치 후 저장
        faiss.write_index(index, str(index_path))
        with open(progress_path, "w", encoding="utf-8") as pf:
            json.dump({"docs_processed": docs_processed}, pf)

    if index is None:
        raise RuntimeError("docstore로부터 인덱스를 재구성하지 못했습니다.")

    print(f"✅ docstore 재구성 완료: {docs_processed:,} documents")
    return index, docs_processed


def build_index(
    arrow_dir: str,
    output_dir: str,
    max_documents: int = None,
    batch_size: int = 32,
    save_every: int = 50000,
    resume: bool = False,
    device_override: str = None,
    docstore_only: bool = False
):
    """
    FAISS 인덱스 생성 메인 함수.
    
    Args:
        arrow_dir: Wiki DPR Arrow 샤드 디렉토리
        output_dir: 인덱스 저장 디렉토리
        max_documents: 처리할 최대 문서 수 (None=전체)
        batch_size: 임베딩 배치 크기
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("FAISS 인덱스 생성 시작")
    print("="*80)
    print(f"Arrow 디렉토리: {arrow_dir}")
    print(f"출력 디렉토리: {output_dir}")
    print(f"최대 문서 수: {max_documents if max_documents else '전체 (21M)'}")
    print(f"배치 크기: {batch_size}")
    print(f"저장 주기: {save_every} docs")
    print(f"재개 모드: {resume}")
    print(f"docstore 전용 모드: {docstore_only}")
    print()
    
    # 1. 모델 로드
    tokenizer = None
    model = None
    if docstore_only:
        device = device_override or "cpu"
        print(f"🔧 디바이스: {device}")
        print("⚠️ docstore 전용 모드: 임베딩/FAISS 생성을 건너뜁니다.\n")
    else:
        from contriever_encode import get_device
        from transformers import AutoTokenizer, AutoModel

        device = device_override or get_device()
        print(f"🔧 디바이스: {device}")
        print(f"🔧 모델 로드 중: {MODEL_ID}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModel.from_pretrained(MODEL_ID).to(device)
        model.eval()
        print("✅ 모델 로드 완료\n")
    
    # 2. Arrow 샤드 로드
    shard_files = load_arrow_shards(arrow_dir)
    if not shard_files:
        raise FileNotFoundError(f"Arrow 샤드를 찾을 수 없습니다: {arrow_dir}")
    print()
    
    # 3. 문서 수집 및 임베딩 생성 (스트리밍)
    docs_processed = 0
    skip_remaining = 0
    docstore_path = output_path / "docstore.jsonl"
    progress_path = output_path / "progress.json"
    docstore_path.parent.mkdir(parents=True, exist_ok=True)

    # FAISS 인덱스 초기화 (차원은 모델 출력 확인 후 생성)
    index = None

    # 재개 모드: 기존 인덱스/진행상황 로드
    if resume:
        if not docstore_only:
            index_path = output_path / "index.faiss"
            if index_path.exists():
                import faiss
                index = faiss.read_index(str(index_path))
                print(f"✅ 기존 인덱스 로드: {index_path} (ntotal={index.ntotal:,})")
        if progress_path.exists():
            with open(progress_path, "r", encoding="utf-8") as f:
                progress = json.load(f)
            docs_processed = int(progress.get("docs_processed", 0))
            print(f"✅ 진행상황 로드: docs_processed={docs_processed:,}")
        elif docstore_path.exists():
            # progress.json이 없으면 docstore.jsonl 라인 수로 추정
            with open(docstore_path, "r", encoding="utf-8") as f:
                docs_processed = sum(1 for _ in f)
            print(f"✅ docstore 기반 진행상황 추정: docs_processed={docs_processed:,}")
        if (not docstore_only) and index is None and docstore_path.exists():
            print("⚠️ 인덱스가 없어서 docstore 기반으로 재구성합니다.")
            index, docs_processed = rebuild_index_from_docstore(
                docstore_path=docstore_path,
                output_path=output_path,
                progress_path=progress_path,
                tokenizer=tokenizer,
                model=model,
                device=device,
                batch_size=batch_size,
                save_every=save_every
            )
        skip_remaining = docs_processed
        if (not docstore_only) and index is not None and index.ntotal != docs_processed:
            print(
                "⚠️ 인덱스와 docstore/진행상황 문서 수가 다릅니다: "
                f"index.ntotal={index.ntotal:,}, docs_processed={docs_processed:,}"
            )
    
    print("📄 문서 처리 중...")
    try:
        for shard_idx, shard_path in enumerate(tqdm(shard_files, desc="Shards")):
            if max_documents and docs_processed >= max_documents:
                break

            for batch in iter_documents_from_shard(shard_path):
                if max_documents and docs_processed >= max_documents:
                    break

                # 남은 문서 수만큼 batch 자르기
                if max_documents is not None:
                    remaining = max_documents - docs_processed
                    if remaining <= 0:
                        break
                    if remaining < batch.num_rows:
                        batch = batch.slice(0, remaining)

                # 재개 모드: 이미 처리한 만큼 skip
                if resume and skip_remaining > 0:
                    if skip_remaining >= batch.num_rows:
                        skip_remaining -= batch.num_rows
                        continue
                    else:
                        batch = batch.slice(skip_remaining)
                        skip_remaining = 0

                data = batch.to_pydict()
                num_docs = len(data["id"])
                if num_docs == 0:
                    continue

                docs = []
                texts = []
                base_doc_index = docs_processed
                for i in range(num_docs):
                    title = data["title"][i] if data["title"][i] else ""
                    text = data["text"][i]
                    full_text = f"{title}\n{text}" if title else text

                    docs.append({
                        "doc_index": base_doc_index + i,
                        "id": str(data["id"][i]),
                        "title": title,
                        "text": text
                    })
                    if not docstore_only:
                        texts.append(full_text)

                if not docstore_only:
                    # 임베딩 생성
                    embeddings = encode_batch(texts, tokenizer, model, device, batch_size).astype("float32")
                    embeddings = normalize_embeddings(embeddings)

                    # 인덱스 초기화
                    if index is None:
                        import faiss
                        dim = embeddings.shape[1]
                        index = faiss.IndexFlatIP(dim)

                    # FAISS 인덱스에 즉시 추가
                    index.add(embeddings)

                # docstore 저장 (JSONL)
                with open(docstore_path, "a", encoding="utf-8") as f:
                    for doc in docs:
                        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

                docs_processed += num_docs

                # 중간 저장
                if docs_processed % save_every == 0:
                    if not docstore_only:
                        import faiss
                        index_path = output_path / "index.faiss"
                        faiss.write_index(index, str(index_path))
                    # 진행상황 저장
                    with open(progress_path, "w", encoding="utf-8") as f:
                        json.dump({"docs_processed": docs_processed}, f)
                    print(f"  ✅ 중간 저장 완료: {docs_processed:,} documents")

            if (shard_idx + 1) % 5 == 0:
                print(f"  처리 완료: {docs_processed:,} documents")
    except KeyboardInterrupt:
        print("\n⚠️ 중단됨: 진행상황 저장 중...")
        if index is not None:
            index_path = output_path / "index.faiss"
            faiss.write_index(index, str(index_path))
        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump({"docs_processed": docs_processed}, f)
        print(f"✅ 저장 완료 (docs_processed={docs_processed:,})")
        return
    
    print(f"\n✅ 총 {docs_processed:,}개 문서 처리 완료\n")

    if docstore_only:
        print("💾 docstore 저장 완료")
        print(f"   ✅ {docstore_path}")
        return

    if index is None:
        raise RuntimeError("인덱스가 생성되지 않았습니다. Arrow 샤드 확인 필요.")

    print("🔧 FAISS 인덱스 생성 완료")
    print(f"   인덱스 타입: IndexFlatIP")
    print(f"   차원: {index.d}")
    print(f"   문서 수: {index.ntotal:,}\n")
    
    # 6. 저장
    print("💾 저장 중...")
    
    # FAISS 인덱스
    index_path = output_path / "index.faiss"
    faiss.write_index(index, str(index_path))
    print(f"   ✅ {index_path}")
    
    # 문서 메타데이터 (JSONL)
    print(f"   ✅ {docstore_path}")
    
    print()
    print("="*80)
    print("🎉 FAISS 인덱스 생성 완료!")
    print("="*80)
    print(f"출력 경로: {output_dir}")
    print(f"  - index.faiss (FAISS 인덱스)")
    print(f"  - docstore.jsonl (문서 메타데이터)")


def main():
    parser = argparse.ArgumentParser(description="Wiki DPR로부터 FAISS 인덱스 생성")
    parser.add_argument(
        "--arrow_dir",
        type=str,
        default="./hf_cache/datasets/facebook___wiki_dpr/psgs_w100.multiset.no_index/0.0.0",
        help="Wiki DPR Arrow 샤드 디렉토리"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./faiss_index",
        help="FAISS 인덱스 출력 디렉토리"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="샘플 모드: 처리할 최대 문서 수 (예: 100000). None=전체"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="임베딩 배치 크기"
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=50000,
        help="인덱스 중간 저장 주기 (docs)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="이전 진행상황에서 재개"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="디바이스 지정 (예: cpu, cuda, mps). 기본값은 자동 선택"
    )
    parser.add_argument(
        "--docstore_only",
        action="store_true",
        help="docstore만 생성/갱신 (임베딩/FAISS 생성 없음)"
    )
    
    args = parser.parse_args()
    
    build_index(
        arrow_dir=args.arrow_dir,
        output_dir=args.output_dir,
        max_documents=args.sample,
        batch_size=args.batch_size,
        save_every=args.save_every,
        resume=args.resume,
        device_override=args.device,
        docstore_only=args.docstore_only
    )


if __name__ == "__main__":
    main()

