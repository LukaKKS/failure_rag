"""
Generator 프롬프트 템플릿

Answer-centric 방식: query + filtered_docs → single answer
"""

from typing import List, Dict, Optional


def build_generation_prompt(
    query: str,
    docs: List[Dict],
    distill_message: Optional[str] = None,
    max_context_length: int = 2000
) -> str:
    """
    생성 프롬프트 빌드 (Answer-centric).
    
    Args:
        query: 사용자 질문
        docs: 검색된 문서 리스트 [{"title", "text", "score"}, ...]
        distill_message: Distillation에서 주입된 가이드 (optional)
        max_context_length: 컨텍스트 최대 문자 수
    
    Returns:
        프롬프트 문자열
    """
    # 1. Distillation 메시지 (있으면 앞에 배치)
    prompt_parts = []
    
    if distill_message:
        prompt_parts.append("=== IMPORTANT GUIDANCE ===")
        prompt_parts.append(distill_message)
        prompt_parts.append("=========================\n")
    
    # 2. 시스템 지시
    prompt_parts.append("You are a helpful AI assistant. Answer the question based on the provided context.")
    prompt_parts.append("")
    
    # 3. 문서 컨텍스트 구성
    context_parts = []
    total_length = 0
    
    for i, doc in enumerate(docs, 1):
        title = doc.get("title", "")
        text = doc.get("text", "")
        score = doc.get("score", 0.0)
        
        doc_text = f"[Document {i}] (Relevance: {score:.3f})\n"
        if title:
            doc_text += f"Title: {title}\n"
        doc_text += f"Text: {text}\n"
        
        if total_length + len(doc_text) > max_context_length:
            break
        
        context_parts.append(doc_text)
        total_length += len(doc_text)
    
    prompt_parts.append("Context:")
    prompt_parts.extend(context_parts)
    prompt_parts.append("")
    
    # 4. 질문 및 응답 형식 요청
    prompt_parts.append(f"Question: {query}")
    prompt_parts.append("")
    prompt_parts.append("Please provide your answer in JSON format:")
    prompt_parts.append('{')
    prompt_parts.append('    "answer": "your concise answer here",')
    prompt_parts.append('    "reasoning": "brief explanation of how you arrived at the answer"')
    prompt_parts.append('}')
    prompt_parts.append("")
    prompt_parts.append("Answer:")
    
    return "\n".join(prompt_parts)


def build_failure_analysis_prompt(
    query: str,
    docs: List[Dict],
    answer: str,
    reasoning: str,
    risk_signals: Dict
) -> str:
    """
    Failure Analysis용 프롬프트.
    
    Args:
        query: 질문
        docs: 검색된 문서
        answer: 생성된 답변
        reasoning: 생성된 reasoning
        risk_signals: Evaluator가 반환한 risk signals
    
    Returns:
        Failure analysis 프롬프트
    """
    prompt_parts = [
        "You are an expert failure analyzer for RAG systems.",
        "",
        "Task: Analyze why the following RAG output might be problematic.",
        "",
        f"Query: {query}",
        "",
        "Retrieved Documents:"
    ]
    
    for i, doc in enumerate(docs[:3], 1):  # 상위 3개만
        prompt_parts.append(f"[Doc {i}] {doc.get('title', '')}: {doc.get('text', '')[:150]}...")
    
    prompt_parts.extend([
        "",
        f"Generated Answer: {answer}",
        f"Generated Reasoning: {reasoning}",
        "",
        "Risk Signals:",
        f"  - Confidence: {risk_signals.get('confidence', 'N/A')}",
        f"  - Consistency: {risk_signals.get('consistency', 'N/A')}",
        f"  - Document Conflict: {risk_signals.get('doc_conflict', 'N/A')}",
        f"  - Risk Score: {risk_signals.get('risk_score', 'N/A')}",
        "",
        "Please identify potential failure modes. Return JSON:",
        '{',
        '    "failure_modes": ["mode1", "mode2", ...],',
        '    "failure_summary": "brief explanation",',
        '    "failure_span": "optional: specific text span that is problematic"',
        '}',
        "",
        "Common failure modes:",
        "- retrieval_failure: relevant docs not retrieved",
        "- hallucination: answer not grounded in docs",
        "- doc_conflict: contradictory information in docs",
        "- ambiguity: question is ambiguous",
        "- reasoning_error: logical error in reasoning",
        "",
        "Analysis:"
    ])
    
    return "\n".join(prompt_parts)




