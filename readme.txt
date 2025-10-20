## main.py 실행 명령어 가이드

 1. 데이터 준비 (Data Preparation)

    - 모든 데이터 생성 (코퍼스 + 테스트셋):
    python main.py prepare-data all

   - RAG 코퍼스만 생성:
    python main.py prepare-data corpus

   - 평가용 테스트셋만 생성:
    python main.py prepare-data test-sets


 2. 인덱스 구축 (Index Building)

    - FAISS 벡터 인덱스 생성:
    python main.py build-index


 3. RAG 파이프라인 테스트 (RAG Pipeline Testing)

    - 대화형으로 RAG 파이프라인 수동 실행:
    python main.py chat "여기에 법률 질문을 입력하세요"


 4. 메인 파이프라인 평가 (Main Pipeline Evaluation)

    - 모든 시나리오 실행 후 결과 요약:
    python main.py evaluate all

    - 특정 시나리오 하나만 실행 (예: `full` 시나리오):
    python main.py evaluate run [시나리오]

    - 저장된 결과 파일로 요약표만 다시 생성:
    python main.py evaluate summarize [타임스탬프]


 5. 독립적인 LLM 검증 (Independent LLM Verification)

    - 컨텍스트 길이별 성능 검증 (`verify_llm_performance.py` 실행):
    python main.py run-test context-length

    - 문서 순서 민감도 검증 (`verify_llm_2.py` 실행):
    python main.py run-test doc-order

    - 컨텍스트 타입(키워드 vs 긴 글) 성능 검증 (`verify_llm_3.py` 실행):
    python main.py run-test context-type
