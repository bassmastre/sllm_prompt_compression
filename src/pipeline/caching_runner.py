# src/pipeline/caching_runner.py

import os
import json
import gc
import pandas as pd
import numpy as np
import evaluate
from tqdm import tqdm
from src.config import cfg
from src.components.retriever import Retriever
from src.components.reranker import Reranker
from src.components.compressor import Compressor
from src.components.generator import Generator

class CachingExperimentRunner:
    def __init__(self, test_data, experiment_group_name: str = "compressor_comparison"):
        print("-> CachingExperimentRunner 초기화...")
        self.test_data = test_data
        self.experiment_group_name = experiment_group_name
        
        # 결과 저장 상위 폴더
        self.output_dir = os.path.join(cfg.paths.eval_results_dir, self.experiment_group_name)
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 캐시 파일 경로
        self.cache_path = os.path.join(self.output_dir, "retriever_reranker_cache.jsonl")
        
        # BERTScore 모델 한 번만 로드 (재사용)
        print("-> BERTScore 모델을 로드합니다...")
        self.bertscore = evaluate.load("bertscore")
        
        # 캐시된 데이터를 메모리에 보관
        self.cached_data = None

    def precompute_and_cache(self):
        """1단계: Retriever와 Reranker를 실행하고 결과를 파일로 캐싱합니다."""
        print(f"\n--- 1단계: 검색/재정렬 결과 캐싱 시작 ---")
        print(f"-> 캐시 파일 위치: {self.cache_path}")

        if os.path.exists(self.cache_path):
            print("-> 이미 캐시 파일이 존재하므로 이 단계를 건너뜁니다.")
            return

        retriever = Retriever()
        reranker = Reranker()
        
        with open(self.cache_path, 'w', encoding='utf-8') as f:
            for item in tqdm(self.test_data, desc="1단계: 캐시 생성 중"):
                retrieved_docs = retriever.retrieve(item['question'], top_k=20)
                reranked_docs = reranker.rerank(retrieved_docs, item['question'])
                
                cache_item = {
                    'question': item['question'],
                    'reference_answer': item['answer'],
                    'true_doc_id': item['id'],
                    'retrieved_ids': [d['id'] for d in retrieved_docs],
                    'reranked_docs': reranked_docs, # rerank 결과는 전체 doc 저장
                }
                f.write(json.dumps(cache_item, ensure_ascii=False) + '\n')
                f.flush()  # 즉시 디스크에 저장
        
        del retriever, reranker
        gc.collect()
        print("-> 캐싱 완료.")

    def load_cache_to_memory(self):
        """캐시 파일을 한 번만 메모리에 로드"""
        if self.cached_data is None:
            print("-> 캐시 파일을 메모리에 로드합니다...")
            with open(self.cache_path, 'r', encoding='utf-8') as f:
                self.cached_data = [json.loads(line) for line in f]
            print(f"-> {len(self.cached_data)}개의 캐시된 항목을 로드했습니다.")
        return self.cached_data

    def run_single_prompt_experiment(self, prompt_name: str):
        """2단계: 메모리의 캐시 데이터를 사용하여 특정 프롬프트 실험 실행 (순차 처리)"""
        print(f"\n--- 2단계: '{prompt_name}' 프롬프트 실험 시작 ---")
        
        # 캐시 데이터 로드
        cached_data = self.load_cache_to_memory()
        
        # 컴포넌트 초기화
        compressor = Compressor(prompt_name=prompt_name)
        generator = Generator()
        
        # 결과 파일 경로
        prompt_result_path = os.path.join(self.output_dir, f"{prompt_name}_raw_results.jsonl")
        
        # 스트리밍 처리: 메모리 효율성을 위해 결과를 즉시 저장
        with open(prompt_result_path, 'w', encoding='utf-8') as f:
            for cached_item in tqdm(cached_data, desc=f"'{prompt_name}' 순차 처리 중"):
                try:
                    # 압축 (LLM 호출)
                    compressed_context, comp_tokens = compressor.compress(
                        cached_item['question'], 
                        cached_item['reranked_docs']
                    )
                    
                    # 생성 (LLM 호출)
                    final_context = [{'commentary': compressed_context}]
                    predicted_answer, gen_tokens = generator.generate_answer(
                        cached_item['question'], 
                        final_context
                    )
                    
                    # 결과 구성
                    result = cached_item.copy()
                    result['prompt_name'] = prompt_name
                    result['predicted_answer'] = predicted_answer
                    result['pre_compression_tokens'] = sum(
                        len(doc.get('commentary', '')) for doc in cached_item['reranked_docs']
                    )
                    result['post_compression_tokens'] = len(compressed_context)
                    result['generation_tokens'] = gen_tokens
                    
                    # 즉시 저장 (메모리 효율성)
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
                    f.flush()
                    
                except Exception as e:
                    print(f"처리 오류 ({prompt_name}): {e}")
                    # 오류 발생시에도 결과 기록
                    error_result = cached_item.copy()
                    error_result['prompt_name'] = prompt_name
                    error_result['predicted_answer'] = "생성 실패"
                    error_result['error'] = str(e)
                    f.write(json.dumps(error_result, ensure_ascii=False) + '\n')
                    f.flush()

        print(f"-> '{prompt_name}' 실험 결과 저장 완료: {prompt_result_path}")
        
        # 컴포넌트 정리
        del compressor, generator
        gc.collect()

    def run_all_experiments(self, prompt_names: list):
        """모든 프롬프트 실험을 순차적으로 실행"""
        print(f"\n--- 전체 실험 시작: {len(prompt_names)}개 프롬프트 ---")
        
        # 캐시 데이터를 미리 로드
        self.load_cache_to_memory()
        
        # 각 프롬프트별로 순차 실행 (ollama 최적화)
        for i, prompt_name in enumerate(prompt_names, 1):
            print(f"\n[{i}/{len(prompt_names)}] 프롬프트 '{prompt_name}' 실행 중...")
            self.run_single_prompt_experiment(prompt_name)

    def summarize_experiments(self, prompt_names: list):
        """3단계: 모든 프롬프트 실험 결과를 취합하여 최종 요약표를 생성합니다."""
        print(f"\n--- 3단계: 최종 결과 요약 시작 ---")
        
        final_summary = []
        
        for name in prompt_names:
            result_path = os.path.join(self.output_dir, f"{name}_raw_results.jsonl")
            if not os.path.exists(result_path):
                print(f"-> 경고: '{name}' 결과 파일이 존재하지 않습니다.")
                continue
                
            # 결과 파일 로드
            with open(result_path, 'r', encoding='utf-8') as f:
                results = [json.loads(line) for line in f]
            
            # 오류 항목 필터링
            valid_results = [r for r in results if 'error' not in r]
            error_count = len(results) - len(valid_results)
            
            if error_count > 0:
                print(f"-> '{name}': {error_count}개 오류 항목 제외")
            
            if not valid_results:
                print(f"-> '{name}': 유효한 결과가 없습니다.")
                continue
            
            # 지표 계산
            k = cfg.experiment.k
            hit_at_k = sum(1 for r in valid_results if r['true_doc_id'] in r['retrieved_ids'][:k]) / len(valid_results)
            
            predictions = [r['predicted_answer'] for r in valid_results]
            references = [r['reference_answer'] for r in valid_results]
            
            # BERTScore 계산 (미리 로드한 모델 재사용)
            bert_results = self.bertscore.compute(
                predictions=predictions, 
                references=references, 
                lang='ko', 
                device='cuda', 
                batch_size=32
            )

            # 토큰 압축률 계산
            avg_pre_tokens = np.mean([r.get('pre_compression_tokens', 0) for r in valid_results])
            avg_post_tokens = np.mean([r.get('post_compression_tokens', 0) for r in valid_results])
            compression_ratio = (avg_pre_tokens - avg_post_tokens) / avg_pre_tokens * 100 if avg_pre_tokens > 0 else 0

            final_summary.append({
                "Prompt_Scenario": name,
                "Dataset_Size": len(valid_results),
                "Error_Count": error_count,
                f"Hit@{k}": f"{hit_at_k:.2%}",
                "BERTScore_P": f"{np.mean(bert_results['precision']):.4f}",
                "BERTScore_R": f"{np.mean(bert_results['recall']):.4f}",
                "BERTScore_F1": f"{np.mean(bert_results['f1']):.4f}",
                "Avg_Pre_Tokens": f"{avg_pre_tokens:.1f}",
                "Avg_Post_Tokens": f"{avg_post_tokens:.1f}",
                "Compression_Ratio": f"{compression_ratio:.1f}%"
            })
            
        summary_df = pd.DataFrame(final_summary)
        summary_path = os.path.join(self.output_dir, "final_summary.csv")
        summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
        
        print("\n" + "="*80 + f"\n      최종 실험 비교 결과\n" + "="*80)
        print(summary_df.to_string(index=False))
        print(f"\n-> 최종 요약표 저장 완료: {summary_path}")
        
        return summary_df

    def cleanup(self):
        """메모리 정리"""
        if self.cached_data:
            del self.cached_data
            self.cached_data = None
        if hasattr(self, 'bertscore'):
            del self.bertscore
        gc.collect()
        print("-> 메모리 정리 완료")