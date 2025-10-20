# src/prompts/compressor_prompts.py
"""
Compressor용 프롬프트 템플릿 모음.
- 모든 템플릿은 {query}, {context} 플레이스홀더를 사용한다.
- {context}에는 "문서 1: ...", "문서 2: ..." 처럼 번호가 매겨진 텍스트가 들어올 수 있다.
- 압축만 수행하고 답변은 생성하지 않음
"""


from typing import Dict

PROMPT_EXPERIMENTS = [
    "BASELINE_COMPRESSION",
    # "FUSION_COMPRESSION",
    "FUSION_COMPRESSION_2",
    # "HIERARCHICAL_COMPRESSION",
    "HIERARCHICAL_COMPRESSION_2",
    # "ACTIVE_COMPRESSION",
    "ACTIVE_COMPRESSION_2",
    # "SELECTIVE_COMPRESSION",
    "SELECTIVE_COMPRESSION_2",
]

# 1) 융합 기반 압축 (Fusion Compression)
FUSION_COMPRESSION_PROMPT_TEMPLATE = """당신은 대한민국 법률 문서 압축 전문가입니다.

주어진 여러 [근거 문서]들을 융합하여 [질문]과 관련된 핵심 정보만 압축해 주세요.

[압축 단계]
1. 각 문서에서 질문과 관련된 핵심 정보만 추출
2. 중복되는 내용 제거  
3. 법적 근거와 결론을 통합하여 정리

[압축 규칙]
- 질문과 직접 관련된 내용만 포함
- 중복 정보는 제거하고 고유한 정보만 보존
- 법조문, 판례, 적용 조건을 명확히 구분

---
[근거 문서]
{context}
---
[질문]
{query}
---
[압축된 핵심 정보]
- 법적 근거: 
- 적용 조건: 
- 결론: """

FUSION_COMPRESSION_PROMPT_TEMPLATE_2 = """당신은 대한민국 법률 전문가입니다.

주어진 여러 [근거 문서]들을 융합하여 [질문]과 관련된 핵심 정보만 압축해 주세요.

[압축 규칙]
- 각 문서에서 질문과 관련된 핵심 정보만 추출
- 중복 정보는 제거하고 고유한 정보만 보존
- 법조문, 판례, 적용 조건을 명확히 구분
- 출력은 1,000자 내외로 작성 

---
[근거 문서]
{context}
---
[질문]
{query}
---
[압축된 핵심 정보]
- 법적 근거: 
- 적용 조건: 
- 결론:
"""


# 2) 계층적 중요도 압축 (Hierarchical Importance Compression)
HIERARCHICAL_COMPRESSION_PROMPT_TEMPLATE = """당신은 대한민국 법률 문서 압축 전문가입니다.

주어진 [근거 문서]들을 중요도별로 계층화하여 [질문]과 관련된 정보만 압축해 주세요.

[계층적 압축 과정]
1차: 질문과 가장 관련성 높은 문서 식별
2차: 선택된 문서에서 핵심 섹션만 추출  
3차: 최종 답변에 필요한 정보만 압축

[압축 규칙]
- 관련성에 따른 우선순위 부여
- 고관련성 정보는 상세히, 저관련성 정보는 간략히
- 각 단계별로 정보 손실 최소화

---
[근거 문서]
{context}
---
[질문]
{query}
---
[1차 선별] 관련성 높은 문서: 
[2차 추출] 핵심 내용: 
[3차 압축] 최종 정보: """

HIERARCHICAL_COMPRESSION_PROMPT_TEMPLATE_2 = """당신은 대한민국 법률 전문가입니다.

주어진 [근거 문서]들을 중요도별로 계층화하여 [질문]과 관련된 정보만 압축해 주세요.

[압축 규칙]
1차: 질문과 가장 관련성 높은 문서 식별
2차: 선택된 문서에서 핵심 섹션만 추출  
3차: 최종 답변에 필요한 정보만 압축
출력은 1,000자 내외로 작성

---
[근거 문서]
{context}
---
[질문]
{query}
---
[1차 선별] 관련성 높은 문서: 
[2차 추출] 핵심 내용: 
[3차 압축] 최종 정보:
"""

# 3) 능동적 압축 (Active Compression)
ACTIVE_COMPRESSION_PROMPT_TEMPLATE = """당신은 대한민국 법률 문서 압축 전문가입니다.

주어진 [근거 문서]들을 순차적으로 읽으면서 [질문]과 관련된 정보를 능동적으로 압축해 주세요.

[능동적 압축 과정]
- 각 문서를 읽으며 질문 답변에 필요한 정보만 누적
- 중복 정보 제거 및 새로운 정보 추가
- 충분한 정보 수집 시 압축 완료

[압축 규칙]
- 순차적 정보 축적 방식 적용
- 중복 제거를 통한 효율적 압축
- 질문 해결에 필수적인 정보 우선 보존

---
[근거 문서]
{context}
---
[질문]
{query}
---
[압축 과정]
누적 정보: """

ACTIVE_COMPRESSION_PROMPT_TEMPLATE_2 = """당신은 대한민국 법률 전문가입니다.

주어진 [근거 문서]들을 순차적으로 읽으면서 [질문]과 관련된 정보를 압축해 주세요.

[압축 규칙]
- 각 문서를 읽으며 질문 답변에 필요한 정보만 누적
- 중복 정보 제거 및 새로운 정보 추가
- 순차적 정보 축적 방식 적용
- 출력은 1,000자 내외로 작성

---
[근거 문서]
{context}
---
[질문]
{query}
---
[압축 과정]
누적 정보:
"""

# 4) 질의 기반 선택적 압축 (Query-aware Selective Compression)
SELECTIVE_COMPRESSION_PROMPT_TEMPLATE = """당신은 대한민국 법률 문서 압축 전문가입니다.

주어진 [근거 문서]들에서 [질문]과의 관련성을 평가하여 선택적으로 압축해 주세요.

[선택적 압축 기준]
- 고관련성: 상세 정보 보존
- 중관련성: 핵심만 추출  
- 저관련성: 제외 또는 최소 정보만

[압축 규칙]
- 질문과의 관련성을 정확히 평가
- 관련성에 따른 차별적 압축 적용
- 불필요한 정보는 과감히 제거

---
[근거 문서]
{context}
---
[질문]
{query}
---
[관련성 평가 및 압축]
선별된 핵심 정보: """

SELECTIVE_COMPRESSION_PROMPT_TEMPLATE_2 = """당신은 대한민국 법률 전문가입니다.
[압축 규칙]에 따라 [근거 문서]를 압축해 주세요.

[압축 규칙]
- [근거 문서]와 [질문]의 관련성 평가
- 선택적으로 요약
- 고관련성: 상세 정보 보존
- 중관련성: 핵심만 추출  
- 저관련성: 제외 또는 최소 정보만
- 출력은 1,000자 내외로 작성

---
[근거 문서]
{context}
---
[질문]
{query}
---
[관련성 평가 및 압축]
선별된 핵심 정보: 
"""

# 5) 베이스라인 압축 (Baseline Compression)
BASELINE_COMPRESSION_PROMPT_TEMPLATE = """[질문]에 답하기 위해 [근거 문서]의 내용을 압축해줘.

- 출력은 1,000자 내외로 작성

[근거 문서]:
{context}
---
[질문]:
{query}
---
[요약]:"""


# 실험에서 사용할 식별자 → 템플릿 매핑
PROMPTS: Dict[str, str] = {
    "BASELINE_COMPRESSION": BASELINE_COMPRESSION_PROMPT_TEMPLATE,
    "FUSION_COMPRESSION": FUSION_COMPRESSION_PROMPT_TEMPLATE,
    "HIERARCHICAL_COMPRESSION": HIERARCHICAL_COMPRESSION_PROMPT_TEMPLATE,
    "ACTIVE_COMPRESSION": ACTIVE_COMPRESSION_PROMPT_TEMPLATE,
    "SELECTIVE_COMPRESSION": SELECTIVE_COMPRESSION_PROMPT_TEMPLATE,
    "FUSION_COMPRESSION_2": FUSION_COMPRESSION_PROMPT_TEMPLATE_2,
    "HIERARCHICAL_COMPRESSION_2": HIERARCHICAL_COMPRESSION_PROMPT_TEMPLATE_2,
    "ACTIVE_COMPRESSION_2": ACTIVE_COMPRESSION_PROMPT_TEMPLATE_2,
    "SELECTIVE_COMPRESSION_2": SELECTIVE_COMPRESSION_PROMPT_TEMPLATE_2,
}


def get_prompt(name: str) -> str:
    if name not in PROMPTS:
        raise KeyError(f"Unknown compressor prompt name: {name}. "
                       f"Available: {', '.join(PROMPTS.keys())}")
    return PROMPTS[name]
