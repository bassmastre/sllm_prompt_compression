# src/components/retriever.py

import faiss
import numpy as np
import json
from sentence_transformers import SentenceTransformer

from src.config import cfg

class Retriever:
    """
    [교체] Faiss를 이용한 Dense Retriever.
    사전 구축된 Faiss 인덱스를 로드하여 의미 기반으로 문서를 검색합니다.
    """
    def __init__(self):
        print("Faiss Dense Retriever 초기화를 시작합니다...")
        
        # 1. 임베딩 모델 로드
        self.model = SentenceTransformer(
            cfg.filter.embedding_model_name, 
            device=cfg.filter.device
        )
        print(f"-> 임베딩 모델 '{cfg.filter.embedding_model_name}' 로드 완료.")
        
        # 2. Faiss 인덱스 및 관련 데이터 로드
        try:
            self.index = faiss.read_index(cfg.retriever.faiss_index_path)
            # np.load는 object array 로드 시 allow_pickle=True가 필요합니다.
            self.doc_ids = np.load(cfg.retriever.ids_path, allow_pickle=True)
            self.doc_map = self._load_corpus_map(cfg.retriever.corpus_path)
            print(f"-> Faiss 인덱스 로드 완료. (총 {self.index.ntotal}개 벡터)")
        except FileNotFoundError as e:
            print(f"오류: Faiss 인덱스 파일 또는 관련 데이터 파일을 찾을 수 없습니다. {e}")
            print("-> `main.py build-index` 명령어를 먼저 실행하여 인덱스를 생성하세요.")
            raise
            
    def _load_corpus_map(self, path: str):
        """문서 ID를 key로, 문서 전체 내용을 value로 하는 딕셔너리를 생성합니다."""
        corpus_map = {}
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                doc_id = item.get('id')
                if doc_id:
                    corpus_map[doc_id] = item
        return corpus_map

    def retrieve(self, query: str, top_k: int = None):
        """
        주어진 쿼리에 대해 Faiss 인덱스에서 상위 K개의 문서를 검색합니다.
        
        Args:
            query (str): 사용자 검색 질문.
            top_k (int, optional): 반환할 문서의 수.
        
        Returns:
            list: 관련성 높은 순서로 정렬된 문서 딕셔너리 리스트.
        """
        if top_k is None:
            top_k = cfg.retriever.bm25_top_k

        # 1. 쿼리를 벡터로 변환 (정규화는 모델 생성 시 적용됨)
        query_embedding = self.model.encode(query, convert_to_numpy=True).astype("float32")
        # Faiss는 2D array를 입력으로 받으므로 차원 확장
        query_embedding = np.expand_dims(query_embedding, axis=0)

        # 2. Faiss에서 유사도 검색
        # search는 (거리, 인덱스)를 반환
        distances, indices = self.index.search(query_embedding, k=top_k)
        
        # 3. 인덱스에 해당하는 원본 문서 ID와 내용 반환
        retrieved_doc_ids = [self.doc_ids[i] for i in indices[0]]
        retrieved_docs = [self.doc_map[doc_id] for doc_id in retrieved_doc_ids if doc_id in self.doc_map]
        
        return retrieved_docs

# --- 단위 테스트용 코드 ---
if __name__ == '__main__':
    try:
        retriever = Retriever()
        test_query = "가장납입의 경우에도 주금납입의 연대책임을 부과하는 규정이 적용되나요?"
        
        retrieved_docs = retriever.retrieve(test_query, top_k=5)
        
        print(f"\n[테스트 쿼리]: {test_query}")
        print("\n[검색 결과 (상위 5개)]:")
        for i, doc in enumerate(retrieved_docs):
            print(f"  {i+1}. ID: {doc.get('id')}, Title: {doc.get('title')}")
            
    except Exception as e:
        print(f"테스트 중 오류 발생: {e}")