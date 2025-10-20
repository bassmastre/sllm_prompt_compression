# build_faiss_index.py

import os
import json
import faiss
import hashlib
import numpy as np
from typing import List, Tuple
from sentence_transformers import SentenceTransformer

from src.config import cfg


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_jsonl_commentary(path: str) -> Tuple[List[str], List[int]]:
    """jsonl에서 text 필드만 추출. (필요 시 다른 키도 허용하도록 조정)"""
    commentary, ids = [], []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            t = obj.get("commentary", "")
            if t:
                commentary.append(t)
                # 외부 id가 있으면 obj.get("id")를 쓰고 없으면 행 index
                ids.append(obj.get("id", i))
    if not commentary:
        raise ValueError(f"{path}에서 유효한 'commentary'를 찾지 못했습니다.")
    return commentary, ids


def main():
    print("▶ RAG 벡터 인덱스 구축 시작")
    os.makedirs(cfg.paths.processed_data_dir, exist_ok=True)
    
    corpus_path = cfg.retriever.corpus_path
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(f"코퍼스가 없습니다: {corpus_path}")

    # 1) 코퍼스 로드
    commentarys, ids = load_jsonl_commentary(corpus_path)
    n = len(commentarys)
    print(f" - 문서 수: {n}")

    # 2) 임베딩 로드/재사용 판단
    reuse = False
    corpus_hash = sha256_file(corpus_path)
    if os.path.exists(cfg.retriever.embedding_path) and os.path.exists(cfg.retriever.meta_path):
        try:
            emb = np.load(cfg.retriever.embedding_path)
            with open(cfg.retriever.meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            cond = (
                meta.get("model_name") == cfg.filter.embedding_model_name
                and meta.get("corpus_hash") == corpus_hash
                and emb.shape[0] == n
            )
            if cond:
                reuse = True
                print(f" - 기존 임베딩 재사용: {cfg.retriever.embedding_path}")
            else:
                print(" - 임베딩/메타 불일치 → 새로 임베딩합니다.")
        except Exception as e:
            print(f" - 임베딩 재사용 실패({e}) → 새로 임베딩합니다.")

    # 3) 임베딩 생성
    if not reuse:
        print(f" - SentenceTransformer 로드: {cfg.filter.embedding_model_name}")
        model = SentenceTransformer(cfg.filter.embedding_model_name)
        emb = model.encode(
            commentarys, 
            batch_size=16, 
            normalize_embeddings=True,
            show_progress_bar=True, 
            convert_to_numpy=True
        ).astype("float32")
        faiss.normalize_L2(emb) # 안전하게 한 번 더 정규화

        print(" - 임베딩 생성 완료.")
        meta = {
            "model_name": cfg.filter.embedding_model_name, 
            "dim": int(emb.shape[1]), 
            "n_docs": n,
            "corpus_path": os.path.abspath(corpus_path), 
            "corpus_hash": corpus_hash,
        }
        np.save(cfg.retriever.embedding_path, emb)
        with open(cfg.retriever.meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f" - 임베딩/메타 저장 완료.")
    else:
        emb = np.load(cfg.retriever.embedding_path).astype("float32")
        faiss.normalize_L2(emb)

    # 4) ID 매핑 저장
    np.save(cfg.retriever.ids_path, np.array(ids, dtype=object))

    # 5) FAISS 인덱스 생성 및 저장
    d = emb.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(emb)
    faiss.write_index(index, cfg.retriever.faiss_index_path)

    print("▶ 완료")
    print(f"   - 인덱스: {cfg.retriever.faiss_index_path}")
    print(f"   - 임베딩: {cfg.retriever.embedding_path} (shape={emb.shape})")
    print(f"   - ID 매핑: {cfg.retriever.ids_path}")

if __name__ == "__main__":
    main()