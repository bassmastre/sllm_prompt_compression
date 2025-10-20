import argparse
import sys
from datetime import datetime

sys.path.append('.') 
from src.config import cfg
from src.pipeline import RAGPipeline
from src.components.retriever import Retriever
from src.components.reranker import Reranker
from src.components.compressor import Compressor
from src.components.generator import Generator
from eval.scripts.run_eval import run_all_evaluation, run_single_scenario, calculate_and_summarize_metrics, SCENARIOS
from src.components.data_loader import main as prepare_data_main
from scripts.build_faiss_index import main as build_index_main
from eval.scripts.verify_llm_performance import main as verify_llm_1_main
from eval.scripts.verify_llm_2 import main as verify_llm_2_main
from eval.scripts.verify_llm_3 import main as verify_llm_3_main


def run_chat_pipeline(args):
    """'chat' 모드: 단일 질문에 대해 RAG 파이프라인을 실행합니다."""
    if not args.query:
        print("오류: 'chat' 모드에서는 질문(query)을 반드시 입력해야 합니다.")
        print("예시: python main.py chat \"상급자가 하급자에게 선물을 줘도 되나요?\"")
        return

    print("대화형 RAG 파이프라인을 시작합니다 (Full Pipeline)...")
    
    # 1. 사용할 모든 컴포넌트를 미리 생성
    retriever = Retriever()
    reranker = Reranker()
    compressor = Compressor(prompt_name='BASIC_SUMMARY') # 기본 요약 프롬프트 사용
    generator = Generator()
    
    # 2. 컴포넌트들을 파이프라인에 '주입'하여 완전한 파이프라인 생성
    #    (Filter를 테스트하고 싶다면 filter_component=Filter() 추가)
    rag_pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        compressor=compressor,
        generator=generator
    )
    print("-" * 50)
    
    result = rag_pipeline.run(args.query)
    
    print("\n" + "="*50)
    print("      최종 RAG 파이프라인 실행 결과")
    print("="*50)
    print(f"\n[입력 질문]\n{args.query}\n")
    print("[최종 답변]")
    print(result.get('answer', '답변을 생성하지 못했습니다.'))
    
    final_context = result.get('final_context_docs', [])
    if final_context and final_context[0].get('id') == 'compressed_context':
        print("\n[답변 근거 (압축된 컨텍스트)]")
        print(final_context[0].get('commentary'))
    else:
        source_ids = [doc.get('id') for doc in final_context]
        print(f"\n[답변 근거 문서 ID]\n{source_ids}")
    
    print("="*50)

def prepare_data_main_wrapper(task):
    """main.py의 인자를 data_loader.py의 main 함수로 전달하기 위한 래퍼 함수"""
    # sys.argv를 임시로 변경하여 prepare_data_main이 인자를 읽도록 함
    original_argv = sys.argv
    sys.argv = [sys.argv[0], task]
    prepare_data_main()
    sys.argv = original_argv 

def main():
    """
    프로젝트의 모든 기능을 제어하는 메인 CLI 컨트롤러.
    """ 
    parser = argparse.ArgumentParser(description="법률 RAG 프로젝트의 메인 컨트롤러")
    subparsers = parser.add_subparsers(dest='command', required=True, help='실행할 작업 선택')

    # 1. 'prepare-data' 명령어 정의
    parser_prepare = subparsers.add_parser('prepare-data', help='RAG 코퍼스 또는 평가용 데이터셋을 생성합니다.')
    parser_prepare.add_argument(
        'task',
        type=str,
        nargs='?',
        default='all',
        choices=['all', 'corpus', 'test-sets'],
        help="생성할 데이터 종류 선택: 'all'(전체), 'corpus'(RAG 코퍼스), 'test-sets'(평가용)"
    )
    parser_prepare.set_defaults(func=lambda args: prepare_data_main_wrapper(args.task))
    
    # 2. 'build-index' 명령어 정의
    parser_index = subparsers.add_parser('build-index', help='FAISS 벡터 인덱스를 생성합니다.')
    parser_index.set_defaults(func=lambda args: build_index_main())

    # 3. 'run-test' 명령어 그룹 정의
    parser_test = subparsers.add_parser('run-test', help='독립적인 검증 스크립트를 실행합니다.')
    test_subparsers = parser_test.add_subparsers(dest='test_script', required=True, help='실행할 검증 스크립트 선택')

    # 3-1. 컨텍스트 길이 테스트
    parser_test1 = test_subparsers.add_parser('context-length', help='컨텍스트 길이에 따른 LLM 성능을 검증합니다 (verify_llm_performance.py).')
    parser_test1.set_defaults(func=lambda args: verify_llm_1_main())

    # 3-2. 문서 순서 테스트
    parser_test2 = test_subparsers.add_parser('doc-order', help='문서 순서 민감도를 검증합니다 (verify_llm_2.py).')
    parser_test2.set_defaults(func=lambda args: verify_llm_2_main())

    # 3-3. 컨텍스트 타입 테스트 (키워드 vs 긴 글)
    parser_test3 = test_subparsers.add_parser('context-type', help='키워드 vs 긴 컨텍스트 성능을 검증합니다 (verify_llm_3.py).')
    parser_test3.set_defaults(func=lambda args: verify_llm_3_main())

    # 4. 'evaluate' 명령어 및 하위 단계별 버튼
    parser_eval = subparsers.add_parser('evaluate', help='성능 평가를 실행합니다.')
    eval_subparsers = parser_eval.add_subparsers(dest='eval_command', required=True, help='평가 단계 선택')

    ### evaluate all: 한 번에 모든 평가 실행
    parser_eval_all = eval_subparsers.add_parser('all', help='모든 평가 시나리오를 실행하고 결과를 요약합니다.')
    parser_eval_all.set_defaults(func=lambda args: run_all_evaluation())

    ### evaluate run: 특정 시나리오만 실행
    parser_eval_run = eval_subparsers.add_parser('run', help='지정한 단일 시나리오만 실행합니다.')
    parser_eval_run.add_argument('scenario_name', choices=SCENARIOS.keys(), help='실행할 시나리오 이름')
    parser_eval_run.set_defaults(func=lambda args: run_single_scenario(
        args.scenario_name,
        datetime.now().strftime("%Y%m%d_%H%M%S")
    ))

    #### evaluate summarize: 특정 실행 결과를 요약
    parser_eval_summarize = eval_subparsers.add_parser('summarize', help='지정한 타임스탬프의 결과들을 요약합니다.')
    parser_eval_summarize.add_argument('timestamp', type=str, help='요약할 결과 파일들의 타임스탬프 (예: 20231027_153000)')
    parser_eval_summarize.set_defaults(func=lambda args: calculate_and_summarize_metrics(args.timestamp))

    # 100. 'chat' 명령어 정의
    parser_chat = subparsers.add_parser('chat', help='단일 질문에 대해 RAG 파이프라인을 실행하여 답변을 받습니다.')
    parser_chat.add_argument('query', type=str, nargs='?', default=None, help='파이프라인에 질의할 사용자 질문입니다.')
    parser_chat.set_defaults(func=run_chat_pipeline)

    args = parser.parse_args()
    args.func(args) # 선택된 명령어에 연결된 함수를 실행

if __name__ == "__main__":
    main()