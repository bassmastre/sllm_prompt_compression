# src/pipeline.py

from tqdm import tqdm
from src.components.retriever import Retriever
from src.components.filter import Filter
from src.components.reranker import Reranker
from src.components.compressor import Compressor
from src.components.generator import Generator

class RAGPipeline:
    """
    Retriever, Filter, Reranker, Compressor, Generator 컴포넌트를
    유연하게 조립하여 실행하는 RAG 파이프라인 클래스.
    """
    def __init__(self, retriever: Retriever, generator: Generator, 
                 filter_component: Filter = None, 
                 reranker: Reranker = None, 
                 compressor: Compressor = None):
        """
        컴포넌트들을 외부에서 주입받아 파이프라인을 초기화합니다.
        - retriever, generator: 필수 컴포넌트
        - filter, reranker, compressor: 선택적 컴포넌트 (None일 경우 해당 단계 건너뜀)
        """
        print("RAG 파이프라인 초기화를 시작합니다...")
        self.retriever = retriever
        self.filter = filter_component
        self.reranker = reranker
        self.compressor = compressor
        self.generator = generator
        
        active_components = [
            "Retriever", 
            "Filter" if self.filter else None,
            "Reranker" if self.reranker else None,
            "Compressor" if self.compressor else None,
            "Generator"
        ]
        print(f"-> 활성화된 컴포넌트: {[c for c in active_components if c]}")

    def run(self, query: str) -> dict:
        """주어진 쿼리에 대해 전체 RAG 파이프라인을 실행합니다."""
        
        print(f"\n[입력 쿼리]: {query}")
        intermediate_results = {}

        # --- 1단계: Retriever ---
        print("\n--- 1단계: Retriever 실행 ---")
        retrieved_docs = self.retriever.retrieve(query, top_k=20)
        intermediate_results['retrieved_docs'] = retrieved_docs
        if not retrieved_docs:
            return {"answer": "관련 문서를 찾지 못했습니다.", "final_context_docs": []}
        
        docs_in_progress = retrieved_docs

        # --- 2단계: Filter (선택적) ---
        if self.filter:
            print("\n--- 2단계: Filter 실행 ---")
            docs_in_progress = self.filter.filter(docs_in_progress, query)
            intermediate_results['filtered_docs'] = docs_in_progress
            if not docs_in_progress:
                return {"answer": "필터링 후 남은 관련 문서가 없습니다.", "final_context_docs": []}

        # --- 3단계: Reranker (선택적) ---
        if self.reranker:
            print("\n--- 3단계: Reranker 실행 ---")
            docs_in_progress = self.reranker.rerank(docs_in_progress, query)
            intermediate_results['reranked_docs'] = docs_in_progress
            if not docs_in_progress:
                return {"answer": "재정렬 후 남은 관련 문서가 없습니다.", "final_context_docs": []}

        # --- 4단계: Compressor (선택적) ---
        if self.compressor:
            print("\n--- 4단계: Compressor 실행 ---")
            compressed_context, _ = self.compressor.compress(query, docs_in_progress)
            intermediate_results['compressed_context'] = compressed_context
            # Generator가 처리할 수 있도록 압축된 컨텍스트를 문서 형태로 변환
            final_context_docs = [{'commentary': compressed_context, 'id': 'compressed_context'}]
        else:
            final_context_docs = docs_in_progress

        print("\n[최종 컨텍스트 문서]:")
        for doc in final_context_docs:
            print(f"  - ID: {doc.get('id', 'N/A')}, 내용: {doc.get('commentary', '')[:50]}...")

        # --- 5단계: Generator ---
        print("\n--- 5단계: Generator 실행 ---")
        answer, _ = self.generator.generate_answer(query, final_context_docs)
        print("-> 답변 생성이 완료되었습니다.")
        
        return {
            "answer": answer,
            "final_context_docs": final_context_docs,
            **intermediate_results
        }
        
# --- 단위 테스트용 코드 (새로운 사용 방식 예시) ---
if __name__ == '__main__':
    # 1. 사용할 모든 컴포넌트를 미리 생성
    retriever = Retriever()
    reranker = Reranker()
    compressor = Compressor(prompt_name='BASIC_SUMMARY') # 사용할 프롬프트 지정
    generator = Generator()
    
    # 2. 컴포넌트들을 파이프라인에 '주입'하여 완전한 파이프라인 생성
    rag_pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        compressor=compressor,
        generator=generator
    )
    
    test_query = "상급자가 하급자에게 선물을 줘도 되나요?"
    result = rag_pipeline.run(test_query)
    
    print("\n" + "="*50 + "\n      최종 RAG 파이프라인 실행 결과\n" + "="*50)
    print(f"\n[질문]\n{test_query}\n")
    print("[최종 답변]")
    print(result['answer'])
    
    source_ids = [doc.get('id') for doc in result.get('reranked_docs', [])]
    print(f"\n[재정렬된 문서 ID]\n{source_ids}")
    print("="*50)