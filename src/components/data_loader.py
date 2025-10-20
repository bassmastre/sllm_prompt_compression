# src/components/data_loader.py

import json
import os
import random
import argparse 
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import cfg

class DataLoader:
    def __init__(self):
        os.makedirs(cfg.paths.processed_data_dir, exist_ok=True)
        self.all_data = None 

    def _load_data_if_needed(self):
        if self.all_data is not None:
            return

        merged_path = cfg.paths.merged_data_path
        
        # 1. 중간 병합 파일이 있는지 확인
        if os.path.exists(merged_path):
            print(f"1. 기존에 병합된 파일 '{merged_path}'을(를) 재사용합니다.")
            with open(merged_path, 'r', encoding='utf-8') as f:
                self.all_data = [json.loads(line) for line in f]
            return

        # 2. 중간 파일이 없으면, 원본 파일 병합 실행
        print("1. 원본 QA 파일 병합을 시작합니다... (최초 1회 실행)")
        json_files = [f for f in os.listdir(cfg.paths.raw_data_dir) if f.startswith('QA_') and f.endswith('.json')]
        
        all_data = []
        for file_name in tqdm(json_files, desc="원본 파일 읽는 중"):
            file_path = os.path.join(cfg.paths.raw_data_dir, file_name)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if 'id' not in data or not data['id']:
                    data['id'] = os.path.splitext(file_name)[0]
                all_data.append(data)
        
        print(f"-> 총 {len(all_data)}개의 문서를 병합했습니다.")
        
        # 3. [중요] 병합된 결과를 중간 파일로 저장
        with open(merged_path, 'w', encoding='utf-8') as f:
            for item in all_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"-> 병합된 중간 파일을 '{merged_path}'에 저장했습니다.")
        
        self.all_data = all_data

    def create_rag_corpus(self):
        corpus_path = cfg.retriever.corpus_path
        if os.path.exists(corpus_path):
            print(f"\n-> RAG 코퍼스 파일이 이미 존재합니다. 건너뜁니다: '{corpus_path}'")
            return
        
        # 파일이 없을 때만 데이터 로딩 실행
        self._load_data_if_needed()
        
        print("\n2. RAG 검색용 코퍼스를 생성합니다...")
        with open(corpus_path, 'w', encoding='utf-8') as f:
            for item in tqdm(self.all_data, desc="코퍼스 생성 중"):
                corpus_item = {
                    "id": item.get("id"), "commentary": item.get("commentary"),
                    "keyword": item.get("keyword"), "reference_rules": item.get("reference_rules"),
                    "title": item.get("title")
                }
                f.write(json.dumps(corpus_item, ensure_ascii=False) + '\n')
        print(f"-> RAG 코퍼스를 '{corpus_path}'에 저장했습니다.")

    def create_tiered_evaluation_sets(self):
        tiers = vars(cfg.experiment.tiers)
        first_tier_name = list(tiers.keys())[0]
        first_tier_path = getattr(cfg.experiment, first_tier_name)

        if os.path.exists(first_tier_path):
            print(f"\n-> 평가용 데이터셋이 이미 존재합니다. 건너뜁니다.")
            return
        
        # 파일이 없을 때만 데이터 로딩 실행
        self._load_data_if_needed()
        
        print("\n3. 다양한 규모의 평가용 QA 데이터셋을 생성합니다...")
        
        qa_pool = [{
            "id": item.get("id"),
            "question": item.get("question"),
            "answer": item.get("answer")
        } for item in self.all_data if item.get('question') and item.get('answer')]
        
        random.shuffle(qa_pool)
        
        for name, size in tiers.items():
            if len(qa_pool) < size:
                print(f"-> 경고: 전체 데이터({len(qa_pool)}개)가 부족하여 '{name}'({size}개) 데이터셋을 최대로 생성합니다.")
                sampled_data = qa_pool
            else:
                sampled_data = qa_pool[:size]

            processed_samples = []
            for item in sampled_data:
                item_copy = item.copy()
                q, a = item_copy.get('question', ''), item_copy.get('answer', '')
                if len(a) <= 10:
                    item_copy['answer'] = a + " " + q
                processed_samples.append(item_copy)
            
            output_path = getattr(cfg.experiment, name)
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in processed_samples:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
            print(f"-> '{name}' 데이터셋 생성 완료 ({len(processed_samples)}개) -> '{output_path}'")

def main():
    parser = argparse.ArgumentParser(description="RAG 데이터셋을 생성합니다.")
    parser.add_argument(
        'task',
        type=str,
        nargs='?',
        default='all',
        choices=['all', 'corpus', 'test-sets'],
        help="실행할 작업을 선택합니다: 'all'(전체), 'corpus'(RAG 코퍼스), 'test-sets'(평가용 테스트셋)"
    )
    args = parser.parse_args()

    loader = DataLoader()
    
    if args.task == 'all':
        print("\n모든 데이터 준비 작업을 시작합니다.")
        loader.create_rag_corpus()
        loader.create_tiered_evaluation_sets()
    elif args.task == 'corpus':
        loader.create_rag_corpus()
    elif args.task == 'test-sets':
        loader.create_tiered_evaluation_sets()
        
    print("\n✅ 선택한 데이터 준비 작업이 완료되었습니다.")

if __name__ == '__main__':
    main()