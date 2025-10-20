# src/components/reranker.py

import torch
from sentence_transformers import SentenceTransformer, util
from src.config import cfg

class Reranker:
    """
    Retriever가 찾은 문서 목록을 임베딩 모델을 사용해
    질문과의 의미적 관련도에 따라 재정렬하는 클래스.
    """
    def __init__(self):
        print("Reranker 초기화를 시작합니다...")
        # Retriever와 동일한 임베딩 모델을 로드하여 일관성 유지
        model_name = cfg.reranker.model_name
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.model = SentenceTransformer(model_name, device=self.device)
        self.model = torch.compile(self.model) # 모델 최적화
        
        self.top_k = cfg.filter.top_k
        print(f"-> Reranker가 준비되었습니다. (모델: {model_name}, 디바이스: {self.device})")

    @torch.no_grad()
    def rerank(self, documents: list[dict], query: str) -> list[dict]:
        """
        코사인 유사도를 계산하여 문서 목록을 재정렬하고 상위 K개를 반환합니다.
        """
        # 1. 문서가 비어있으면 오류 방지를 위해 즉시 빈 리스트 반환
        if not documents:
            return []

        # 2. 질문과 문서들의 'commentary' 내용을 임베딩으로 변환
        query_embedding = self.model.encode(
            query, 
            convert_to_tensor=True, 
            normalize_embeddings=True
        )
        
        corpus_embeddings = self.model.encode(
            [doc.get('commentary', '') for doc in documents],
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        # 3. 질문 임베딩과 모든 문서 임베딩 간의 코사인 유사도 점수 계산
        cosine_scores = util.pytorch_cos_sim(query_embedding, corpus_embeddings)[0]

        # 4. 점수를 기준으로 문서와 점수를 함께 내림차순으로 정렬
        #    - scores.topk를 사용하면 더 효율적으로 상위 K개를 찾을 수 있음
        top_results = torch.topk(cosine_scores, k=min(self.top_k, len(documents)))
        
        # 5. 정렬된 순서에 맞는 '문서 딕셔너리'를 top_k 개수만큼 선택하여 반환
        reranked_docs = [documents[i] for i in top_results.indices]
        
        return reranked_docs