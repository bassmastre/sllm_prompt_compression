# run_compressor_comparison.py

import json
from src.config import cfg
from src.pipeline.caching_runner import CachingExperimentRunner

PROMPT_EXPERIMENTS = [
    "BASELINE_COMPRESSION",
    "FUSION_COMPRESSION",
    "HIERARCHICAL_COMPRESSION",
    "ACTIVE_COMPRESSION",
    "SELECTIVE_COMPRESSION",
]

def main():
    print("="*50)
    print("RAG Compressor 프롬프트 비교 실험을 시작합니다.")
    print("="*50)

    # 1. 테스트 데이터 미리 로드 (한 번만)
    test_data_path = getattr(cfg.experiment, cfg.experiment.mode)
    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = [json.loads(line) for line in f]
    print(f"-> 테스트 데이터 로드 완료: {len(test_data)}개 항목")

    # 2. 실험 Runner 초기화
    runner = CachingExperimentRunner(test_data)

    # 3. 1단계: 검색/재정렬 결과 캐싱 실행
    runner.precompute_and_cache()
    
    # 4. 2단계: 정의된 프롬프트 목록을 순회하며 압축/생성 실험 실행
    for prompt_name in PROMPT_EXPERIMENTS:
        runner.run_single_prompt_experiment(prompt_name)
    
    # 5. 3단계: 모든 실험 결과 종합 및 요약
    runner.summarize_experiments(PROMPT_EXPERIMENTS)
    
    print("\n="*50)
    print("🎉 모든 비교 실험이 완료되었습니다.")
    print("="*50)

if __name__ == "__main__":
    main()