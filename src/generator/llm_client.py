"""
LLM 클라이언트 모듈

OpenAI API를 사용한 LLM 호출 인터페이스.
환경변수 OPENAI_API_KEY 필요.

나중에 로컬 모델(vLLM 등)로 교체 가능하도록 인터페이스 통일.

사용법:
    from llm_client import generate
    
    response = generate(
        prompt="What is 2+2?",
        max_tokens=100,
        temperature=0.7
    )
"""

import os
from typing import Optional
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()


def generate(
    prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.7,
    model: str = "gpt-3.5-turbo"
) -> str:
    """
    LLM에 프롬프트를 전송하고 응답을 받습니다.
    
    Args:
        prompt: 입력 프롬프트
        max_tokens: 최대 생성 토큰 수
        temperature: 샘플링 온도 (0.0=deterministic, 1.0=random)
        model: 사용할 모델 이름
    
    Returns:
        생성된 텍스트
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "OpenAI 패키지가 설치되지 않았습니다. "
            "pip install openai 를 실행하세요."
        )
    
    # API 키 확인
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY 환경변수가 설정되지 않았습니다.\n"
            "export OPENAI_API_KEY='your-api-key' 를 실행하세요."
        )
    
    client = OpenAI(api_key=api_key)
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=max_tokens,
        temperature=temperature
    )
    
    return response.choices[0].message.content


def main():
    """테스트용 메인 함수."""
    test_prompt = "What is the capital of France? Answer briefly."
    
    print("🤖 LLM 클라이언트 테스트\n")
    print(f"Prompt: {test_prompt}\n")
    
    try:
        response = generate(test_prompt, max_tokens=50, temperature=0.7)
        print(f"Response: {response}")
    except Exception as e:
        print(f"❌ 에러: {e}")
        print("\n환경변수 설정 예시:")
        print("export OPENAI_API_KEY='sk-...'")


if __name__ == "__main__":
    main()

