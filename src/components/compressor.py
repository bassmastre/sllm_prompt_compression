# src/components/compressor.py
import sys
import os
from typing import List, Dict, Tuple, Optional

# --- Path setup ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.config import cfg
from src.components.generator import Generator
from src.prompts.compressor_prompts import get_prompt


class Compressor:
    def __init__(self, prompt_name: Optional[str] = None, model_name: Optional[str] = None):
        print("-> Compressor 초기화를 시작합니다...")
        self.model_name = model_name or getattr(cfg.compressor, "ollama_model_name")
        self.llm_client = Generator(model_name=self.model_name)

        default_prompt_name = prompt_name or getattr(cfg.compressor, "prompt_name", "INTEGRATED_COMPRESSION")
        self.prompt_template = get_prompt(default_prompt_name)
        self.prompt_name = default_prompt_name
        print(f"-> Compressor가 준비되었습니다. (model={self.model_name}, prompt='{self.prompt_name}')")

        # Ollama 옵션 (cfg에서 오버라이드 가능)
        self.ollama_options = {
            "temperature": getattr(cfg.compressor, "temperature", 0.2),
            "top_p": getattr(cfg.compressor, "top_p", 0.9),
            "num_ctx": getattr(cfg.compressor, "num_ctx", 2048),
            "num_predict": getattr(cfg.compressor, "num_predict", 256),
            "repeat_penalty": getattr(cfg.compressor, "repeat_penalty", 1.1),
        }
        # 선택적 옵션
        seed = getattr(cfg.compressor, "seed", None)
        if seed is not None:
            self.ollama_options["seed"] = seed
        stop = getattr(cfg.compressor, "stop", None)
        if stop:
            self.ollama_options["stop"] = stop

        self.keep_alive = getattr(cfg.compressor, "keep_alive", "5m")

    def set_prompt(self, prompt_name: str) -> None:
        """실험 중 런타임에 프롬프트 스위칭."""
        self.prompt_template = get_prompt(prompt_name)
        self.prompt_name = prompt_name

    @staticmethod
    def _safe_format(template: str, *, query: str, context: str) -> str:
        """입력 내 중괄호로 인한 .format KeyError 방지."""
        q = (query or "").replace("{", "{{").replace("}", "}}")
        c = (context or "").replace("{", "{{").replace("}", "}}")
        return template.format(query=q, context=c)

    def compress(self, query: str, documents: List[Dict]) -> Tuple[str, int]:
        if not documents:
            return "", 0

        # 번호를 붙여 컨텍스트 구성
        doc_texts = []
        for i, doc in enumerate(documents, start=1):
            doc_id = doc.get("id", f"doc_{i}")
            commentary = doc.get("commentary", "내용 없음")
            keyword = doc.get("keyword", "정보 없음")
            rules = doc.get("reference_rules", "정보 없음")

            text = (
                f"문서 {i} (id={doc_id})\n"
                f"키워드: {keyword}\n"
                f"참조 규정: {rules}\n"
                f"해설: {commentary}"
            )
            doc_texts.append(text)

        context_str = "\n\n---\n\n".join(doc_texts)
        prompt = self._safe_format(self.prompt_template, query=query, context=context_str)

        # Ollama 호출 (옵션/keep_alive 포함)
        summary_obj = self.llm_client.client.generate(
            model=self.llm_client.model_name,
            prompt=prompt,
            stream=False,
            options=self.ollama_options,
            keep_alive=self.keep_alive,
        )

        summary_text = summary_obj.get("response", "").strip()
        input_tokens = summary_obj.get("prompt_eval_count", 0)
        return summary_text, input_tokens
