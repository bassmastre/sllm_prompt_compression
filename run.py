# run.py
import subprocess
import sys
import time

def run_command(description: str, command: list[str]):
    """
    주어진 명령어와 설명을 출력하고 실행합니다.
    오류가 발생하면 스크립트를 중단합니다.
    """
    print("===============================================")
    print(f"✅ {description}")
    print(f"▶️  실행 명령어: {' '.join(command)}")
    print("===============================================")
    
    try:
        # check=True: 명령어가 실패(0이 아닌 종료 코드)하면 예외를 발생시켜 스크립트를 중단
        subprocess.run(command, check=True)
        time.sleep(2) # 각 단계 후 결과 확인을 위해 2초 대기
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 오류 발생: '{description}' 단계에서 실패했습니다.")
        print(f"종료 코드: {e.returncode}")
        sys.exit(1) # 스크립트 중단
    except FileNotFoundError:
        print(f"\n❌ 오류: '{command[0]}' 명령을 찾을 수 없습니다. Python이 PATH에 설정되었는지 확인하세요.")
        sys.exit(1)

def main():
    """
    RAG 파이프라인의 모든 단계를 순차적으로 실행합니다.
    """
    # 실행할 명령어 리스트 정의
    # sys.executable: 현재 사용 중인 파이썬 인터프리터를 사용 (가상환경 등 보장)
    steps = [
        (
            "STEP 1: RAG 코퍼스 및 평가 데이터셋 생성",
            [sys.executable, "main.py", "prepare-data", "all"]
        ),
        (
            "STEP 2: FAISS 벡터 인덱스 구축",
            [sys.executable, "main.py", "build-index"]
        ),
        (
            "STEP 3: LLM 자체 성능 검증",
            [sys.executable, "main.py", "verify-llm"]
        ),
        (
            "STEP 4: 전체 RAG 파이프라인 평가",
            [sys.executable, "main.py", "evaluate", "all"]
        )
    ]

    # 정의된 단계를 순서대로 실행
    for description, command in steps:
        run_command(description, command)

    print("\n===============================================")
    print("🎉 모든 파이프라인 단계가 성공적으로 완료되었습니다!")
    print("===============================================")

if __name__ == "__main__":
    main()