"""
Contriever (MS MARCO) 임베딩 유틸 스크립트

기능:
 - facebook/contriever-msmarco 모델 로드
 - 문장 리스트를 입력받아 mean pooling 임베딩 반환
 - 예제 실행 (main)

환경:
 - transformers
 - torch
 - (선택) HF_HOME 설정 시 캐시 위치 지정 가능
"""

import torch
from transformers import AutoTokenizer, AutoModel
from typing import List


MODEL_ID = "facebook/contriever-msmarco"


def mean_pooling(token_embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Attention mask를 적용한 mean pooling."""
    token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
    return token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]


def get_device() -> str:
    """가용한 가속기(CUDA/MPS) 우선 선택."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode_sentences(sentences: List[str]) -> torch.Tensor:
    """
    문장 리스트를 입력받아 Contriever 임베딩을 반환합니다.

    Args:
        sentences: 임베딩할 문장 리스트
    Returns:
        shape (batch, hidden_size)의 torch.Tensor
    """
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device)

    inputs = tokenizer(
        sentences,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    embeddings = mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
    return embeddings.cpu()


def main():
    sample_sentences = [
        "Where was Marie Curie born?",
        "Maria Sklodowska, later known as Marie Curie, was born on November 7, 1867.",
        "Born in Paris on 15 May 1859, Pierre Curie was the son of Eugène Curie, a doctor of French Catholic origin from Alsace.",
    ]
    device = get_device()
    print(f"Using device: {device}")
    emb = encode_sentences(sample_sentences)
    print("Embeddings shape:", emb.shape)  # (batch, hidden_dim)
    print("First vector (truncated):", emb[0][:5])


if __name__ == "__main__":
    main()

