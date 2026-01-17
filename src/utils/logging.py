"""
Logging 유틸리티
"""

import logging
from pathlib import Path
from datetime import datetime


def setup_logger(
    name: str = "rag",
    log_dir: str = "outputs/logs",
    level: int = logging.INFO
) -> logging.Logger:
    """
    Logger 설정.
    
    Args:
        name: Logger 이름
        log_dir: 로그 파일 저장 디렉토리
        level: 로깅 레벨
    
    Returns:
        Logger 객체
    """
    # 로그 디렉토리 생성
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # 로그 파일명 (타임스탬프)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_path / f"{name}_{timestamp}.log"
    
    # Logger 설정
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 파일 핸들러
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    
    # 콘솔 핸들러
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    
    # 포맷터
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 핸들러 추가
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger




