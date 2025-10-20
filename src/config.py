# src/config.py

import torch
from .utils import load_config # utils.py에 추가했다면

# YAML 설정 파일을 로드하여 cfg 객체로 만듭니다.
cfg = load_config()

# DEVICE는 코드 실행 시점에 동적으로 결정되므로 여기서 추가해줍니다.
cfg.filter.device = "cuda" if torch.cuda.is_available() else "cpu"