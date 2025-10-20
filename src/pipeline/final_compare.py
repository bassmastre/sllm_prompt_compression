#src/pipeline/final_compare.py

import sys
import os
import gc
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
import evaluate

# --- 환경 설정 ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

# --- 필요한 컴포넌트 임포트 ---
from src.config import cfg
from src.components.retriever import Retriever
from src.components.reranker import Reranker
from src.components.compressor import Compressor
from src.components.generator import Generator
from src.prompts.compressor_prompts import PROMPT_EXPERIMENTS

# --- 실험 변수 정의 ---
EXPERIMENT_GROUP = "context_length_and_compression_prompt_1000_limit"
PROMPTS_TO_TEST = PROMPT_EXPERIMENTS
# PROMPTS_TO_TEST = ["NO_COMPRESSION"]
CONTEXT_K_VALUES = [20, 15, 10, 5, 3]
MAX_K = CONTEXT_K_VALUES[0]

def create_retrieval_cache(test_data, cache_path):
    """1단계: 최대 K값(이제 10)으로 문서를 검색/재정렬하여 단일 캐시 파일을 생성합니다."""
    if os.path.exists(cache_path):
        print(f"-> 캐시 파일 '{cache_path}'가 이미 존재하여 이 단계를 건너뜁니다.")
        return
    print(f"\n--- 1단계: 검색/재정렬 결과 캐싱 시작 (Top-K={MAX_K}) ---")
    retriever = Retriever()
    reranker = Reranker()
    with open(cache_path, 'w', encoding='utf-8') as f:
        for item in tqdm(test_data, desc=f"캐시 생성 중 (k={MAX_K})"):
            retrieved_docs = retriever.retrieve(item['question'], top_k=MAX_K)
            reranked_docs = reranker.rerank(retrieved_docs, item['question'])
            cache_item = {
                'question': item['question'],
                'answer': item['answer'],
                'id': item['id'],
                'reranked_docs': reranked_docs,
            }
            f.write(json.dumps(cache_item, ensure_ascii=False) + '\n')
    del retriever, reranker
    gc.collect()
    print("-> 캐싱 완료.")

def run_generation_experiments(cache_path):
    """2단계: 캐시를 불러와 시나리오(압축/무압축) 및 K값에 맞게 생성 실험을 수행합니다."""
    print(f"\n--- 2단계: 생성 실험 시작 ---")
    with open(cache_path, 'r', encoding='utf-8') as f:
        cached_data = [json.loads(line) for line in f]
    all_results = []
    
    for prompt_name in PROMPTS_TO_TEST:
        if prompt_name == "NO_COMPRESSION":
            print(f"\n-> 'NO_COMPRESSION' (압축 없음) 베이스라인 처리 중...")
            compressor = None # 압축기는 사용하지 않음
        else:
            print(f"\n-> '{prompt_name}' 프롬프트 처리 중...")
            compressor = Compressor(prompt_name=prompt_name)
        
        generator = Generator()

        try:    
            for item in tqdm(cached_data, desc=f"'{prompt_name}' 생성 중"):
                for k in CONTEXT_K_VALUES:
                    context_slice = item['reranked_docs'][:k]
                    try:
                        if prompt_name == "NO_COMPRESSION":
                            uncompressed_context = "\n\n".join([doc.get('commentary', '') for doc in context_slice])
                            final_context = uncompressed_context
                            pre_tokens = len(final_context)
                            post_tokens = pre_tokens
                        else:
                            compressed_context, _ = compressor.compress(item['question'], context_slice)
                            final_context = compressed_context
                            pre_tokens = sum(len(doc.get('commentary', '')) for doc in context_slice)
                            post_tokens = len(final_context)
                        
                        predicted_answer, input_tokens = generator.generate_answer(item['question'], [{'commentary': final_context}])
                        post_tokens = input_tokens
                        if prompt_name == "NO_COMPRESSION":
                            uncompressed_context = "\n\n".join([doc.get('commentary', '') for doc in context_slice])
                            pre_tokens = len(uncompressed_context)
                        else:
                            pre_tokens = sum(len(doc.get('commentary', '')) for doc in context_slice)

                        result = item.copy()
                        result.update({
                            'prompt_name': prompt_name,
                            'context_k': k,
                            'predicted_answer': predicted_answer,
                            'pre_compression_tokens': pre_tokens,
                            'post_compression_tokens': post_tokens,
                            'error': None
                        })
                        all_results.append(result)

                    except Exception as e:
                        print(f"처리 오류 ({prompt_name}, k={k}): {e}")
                        error_result = item.copy()
                        error_result.update({
                            'prompt_name': prompt_name,
                            'context_k': k,
                            'predicted_answer': "생성 실패",
                            'error': str(e)
                        })
                        all_results.append(error_result)
        finally:
            print("✅ 세트 종료: Ollama 모델 VRAM 언로드")
            try:
                generator.unload_model()
            except Exception as e:
                print(f"[warn] 세트 종료 언로드 실패: {e}")

        del compressor, generator
        gc.collect()
        
    return all_results

def summarize_results(results, output_dir):
    """3단계: 모든 실험 결과를 그룹별로 취합하고 최종 요약표를 생성합니다."""
    # (이 함수는 변경할 필요 없음)
    print("\n--- 3단계: 최종 결과 요약 시작 ---")
    if not results:
        print("-> 처리할 결과가 없습니다.")
        return
    df = pd.DataFrame(results)
    
    bertscore = evaluate.load("bertscore")
    final_summary = []
    for group_name, group_df in df.groupby(['prompt_name', 'context_k']):
        prompt, k = group_name

        raw_results_path = os.path.join(output_dir, f"raw_results_{prompt}_k{k}.csv")
        group_df.to_csv(raw_results_path, index=False, encoding='utf-8-sig')
        print(f"✅ '{prompt}' (k={k}) 상세 결과 저장 완료: {raw_results_path}")

        valid_results = group_df[group_df['error'].isna()]
        if valid_results.empty:
            continue
        predictions = valid_results['predicted_answer'].tolist()
        references = valid_results['answer'].tolist()
        bert_results = bertscore.compute(
            predictions=predictions, references=references, lang='ko', device='cuda', batch_size=32
        )
        avg_pre_tokens = valid_results['pre_compression_tokens'].mean()
        avg_post_tokens = valid_results['post_compression_tokens'].mean()
        compression_ratio = (avg_pre_tokens - avg_post_tokens) / avg_pre_tokens * 100 if avg_pre_tokens > 0 else 0
        final_summary.append({
            "Prompt_Scenario": prompt,
            "Context_K": k,
            "Dataset_Size": len(valid_results),
            "Error_Count": len(group_df) - len(valid_results),
            "BERTScore_P": np.mean(bert_results['precision']),
            "BERTScore_R": np.mean(bert_results['recall']),
            "BERTScore_F1": np.mean(bert_results['f1']),
            "Avg_Pre_Tokens": avg_pre_tokens,
            "Avg_Post_Tokens": avg_post_tokens,
            "Compression_Ratio(%)": compression_ratio,
        })
    summary_df = pd.DataFrame(final_summary).sort_values(by=['Prompt_Scenario', 'Context_K'], ascending=[True, False])
    summary_path = os.path.join(output_dir, "final_summary.csv")
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig', float_format='%.4f')
    print("\n" + "="*80)
    print("✅ 모든 비교 실험 완료! 최종 결과:")
    print("="*80)
    print(summary_df.to_string(index=False, float_format="%.4f"))
    print(f"\n최종 요약표가 다음 위치에 저장되었습니다: {summary_path}")

def main():
    """실험 전체를 조율하는 메인 함수"""
    test_data_path = getattr(cfg.experiment, cfg.experiment.mode)
    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = [json.loads(line) for line in f]
    output_dir = os.path.join(cfg.paths.eval_results_dir, EXPERIMENT_GROUP)
    os.makedirs(output_dir, exist_ok=True)
    cache_path = os.path.join(output_dir, f"retrieved_top{MAX_K}_cache.jsonl")
    create_retrieval_cache(test_data, cache_path)
    final_results = run_generation_experiments(cache_path)
    summarize_results(final_results, output_dir)
    print("\n🎉 모든 작업이 완료되었습니다.")

if __name__ == "__main__":
    main()