# run_evaluation.py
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
        subprocess.run(command, check=True)
        time.sleep(2)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 오류 발생: '{description}' 단계에서 실패했습니다.")
        print(f"종료 코드: {e.returncode}")
        sys.exit(1)
    except FileNotFoundError:
        print(f"\n❌ 오류: '{command[0]}' 명령을 찾을 수 없습니다. Python이 PATH에 설정되었는지 확인하세요.")
        sys.exit(1)

def main():
    """
    RAG 파이프라인의 평가 단계를 순차적으로 실행합니다.
    (데이터 준비 및 인덱싱 단계는 건너뜁니다)
    """
    steps = [
        (
            "STEP 1: LLM 자체 성능 검증",
            [sys.executable, "main.py", "verify-llm"]
        ),
        # (
        #     "STEP 2: 전체 RAG 파이프라인 평가",
        #     [sys.executable, "main.py", "evaluate", "all"]
        # )
    ]

    print("🚀 RAG 평가 파이프라인을 시작합니다. (인덱싱 단계는 건너뜁니다)")
    for description, command in steps:
        run_command(description, command)

    print("\n===============================================")
    print("🎉 모든 평가 단계가 성공적으로 완료되었습니다!")
    print("===============================================")

if __name__ == "__main__":
    main()