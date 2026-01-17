"""
평가 메트릭 유틸리티
"""

import re
from typing import List, Set
from collections import Counter


def normalize_answer(text: str) -> str:
    """답변 정규화 (소문자, 공백, 특수문자 제거)."""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()


def exact_match(prediction: str, ground_truth: str) -> float:
    """
    Exact Match (EM).
    
    Args:
        prediction: 예측 답변
        ground_truth: 정답
    
    Returns:
        1.0 (일치) or 0.0 (불일치)
    """
    pred_norm = normalize_answer(prediction)
    gt_norm = normalize_answer(ground_truth)
    return 1.0 if pred_norm == gt_norm else 0.0


def f1_score(prediction: str, ground_truth: str) -> float:
    """
    Token-level F1 score.
    
    Args:
        prediction: 예측 답변
        ground_truth: 정답
    
    Returns:
        F1 score (0.0 ~ 1.0)
    """
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    
    if not pred_tokens or not gt_tokens:
        return 0.0
    
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_common = sum(common.values())
    
    if num_common == 0:
        return 0.0
    
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def accuracy(predictions: List[str], ground_truths: List[str]) -> float:
    """
    Accuracy (EM 평균).
    
    Args:
        predictions: 예측 답변 리스트
        ground_truths: 정답 리스트
    
    Returns:
        Accuracy (0.0 ~ 1.0)
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have same length")
    
    if not predictions:
        return 0.0
    
    em_scores = [exact_match(pred, gt) for pred, gt in zip(predictions, ground_truths)]
    return sum(em_scores) / len(em_scores)


def multi_answer_exact_match(prediction: str, ground_truths: List[str]) -> float:
    """
    Multiple ground truth가 있을 때 EM.
    
    하나라도 일치하면 1.0
    
    Args:
        prediction: 예측 답변
        ground_truths: 정답 리스트
    
    Returns:
        1.0 or 0.0
    """
    for gt in ground_truths:
        if exact_match(prediction, gt) == 1.0:
            return 1.0
    return 0.0


def multi_answer_f1(prediction: str, ground_truths: List[str]) -> float:
    """
    Multiple ground truth가 있을 때 F1.
    
    최대 F1 반환
    
    Args:
        prediction: 예측 답변
        ground_truths: 정답 리스트
    
    Returns:
        Max F1 score
    """
    f1_scores = [f1_score(prediction, gt) for gt in ground_truths]
    return max(f1_scores) if f1_scores else 0.0




