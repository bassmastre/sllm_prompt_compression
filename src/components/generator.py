# src/components/generator.py

import ollama
from src.config import cfg

PROMPT_TEMPLATE = """당신은 대한민국 법률에 대해 상세히 알고 있는 법률 전문가입니다.
주어진 [근거 문서] 내용을 참고해서 사용자의 [질문]에 대해 답변해 주세요.

[중요 규칙]
- 반드시 [근거 문서]에 명시된 내용으로만 답변해야 합니다. 당신의 사전 지식을 사용하지 마세요.
- 간결하고 명확하게 답변해 주세요.

---
[근거 문서]
{context}
---
[질문]
{query}
---
[답변]
"""

NO_CONTEXT_PROMPT_TEMPLATE = """당신은 대한민국 법률에 대해 상세히 알고 있는 법률 전문가입니다.
사전 지식을 최대한 활용하여 사용자의 [질문]에 대해 간결하고 명확하게 답변해 주세요.

[질문]: {query}

[답변]:
"""

class Generator:
    """
    3단계: Ollama를 사용하여 최종 컨텍스트 기반으로 답변을 생성하는 클래스.
    """
    def __init__(self, model_name: str = None):
        print("Ollama Generator를 초기화합니다...")
        self.model_name = model_name or cfg.generator.ollama_model_name
        self.client = ollama.Client()
        print("-> Ollama Generator가 준비되었습니다.")
        
    def unload_model(self):
        """
        Ollama 측 모델 프로세스를 VRAM에서 즉시 내립니다.
        빈 프롬프트 + keep_alive=0 이 공식적인 언로드 방식입니다.
        """
        try:
            # 빈 프롬프트로 언로드 트리거
            self.client.generate(
                model=self.model_name,
                prompt="",
                stream=False,
                keep_alive=0
            )
            print("-> Ollama 모델 언로드 완료(VRAM 해제).")
        except Exception as e:
            print(f"[warn] Ollama 모델 언로드 실패: {e}")

    def _create_context_string(self, context_docs: list[dict]) -> str:
        """Filter가 반환한 문서 리스트를 프롬프트에 넣을 단일 문자열로 만듭니다."""
        if not context_docs:
            return "제공된 근거 문서가 없습니다."
            
        return "\n\n".join([
            f"[문서 ID: {doc.get('id', 'N/A')}]\n"
            f"내용: {doc.get('commentary', '')}"
            for doc in context_docs
        ])

    def generate_answer(self, query: str, context_docs: list[dict]) -> tuple[str, int]:
        final_prompt = ""
        
        if not context_docs:
            final_prompt = NO_CONTEXT_PROMPT_TEMPLATE.format(query=query)
        else:
            context_str = self._create_context_string(context_docs)
            final_prompt = PROMPT_TEMPLATE.format(context=context_str, query=query)
        
        try:
            response_obj = self.client.generate(
                model=self.model_name,
                prompt=final_prompt,
                stream=False
            )
            answer_text = response_obj.get("response", "").strip()
            input_tokens = response_obj.get("prompt_eval_count", 0)
            
            return answer_text, input_tokens
            
        except Exception as e:
            print(f"Ollama API 호출 중 오류 발생: {e}")
            return "답변 생성에 실패했습니다.", 0

# --- 단위 테스트용 코드 수정 ---
if __name__ == '__main__':
    test_docs = [
        {'id': 'QA_00002', 'commentary': '직무상 명령에 복종하는 관계일 때 상급자와 하급자 관계가 성립하며, 이는 원칙적으로 같은 공공기관 소속 공직자 사이에서만 가능하다.'},
        {'id': 'QA_00001', 'commentary': '상급 공직자는 하급 공직자에게 위로, 격려, 포상 등의 목적으로 금품을 제공할 수 있다. 이는 청탁금지법 예외 사유에 해당한다.'}
    ]
    test_query = "상급자가 하급자에게 선물을 줘도 되나요?"

    generator = Generator()
    # 반환값이 튜플이므로 두 변수로 받음
    answer, tokens = generator.generate_answer(test_query, test_docs)
    
    print("\n--- 생성된 답변 ---")
    print(answer)
    print(f"\n--- 입력 토큰 수 ---")
    print(tokens)