import os
import csv
import json
import glob
from tqdm import tqdm

INPUT_DIR = "eval/results/context_length_and_compression(1000_k15)"
OUTPUT_DIR = "data_jsonl_no_compression" # 변환된 JSONL 파일이 저장될 새 폴더

COLUMN_MAPPING = {
    'question': ['question', '질문', 'query'],
    'answer': ['answer', 'reference_answer', '정답', 'reference'],
    'predicted_answer': ['predicted_answer', '모델의 답변', 'prediction'],
    'id': ['id'] # ID도 함께 저장
}

def get_column_names(header):
    found_columns = {}
    if not header: return {}
    header_lower = [h.lower().strip() for h in header]
    for standard_name, possible_names in COLUMN_MAPPING.items():
        for p_name in possible_names:
            try:
                idx = header_lower.index(p_name.lower())
                found_columns[standard_name] = header[idx]
                break
            except ValueError:
                continue
    return found_columns

def main():
    print(f"'{INPUT_DIR}' 폴더의 CSV 파일들을 JSONL로 변환합니다...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    csv_files = glob.glob(os.path.join(INPUT_DIR, "raw_results_*.csv"))
    
    for csv_file in tqdm(csv_files, desc="Converting CSV to JSONL"):
        base_name = os.path.basename(csv_file).replace('.csv', '.jsonl')
        jsonl_path = os.path.join(OUTPUT_DIR, base_name)
        
        try:
            with open(csv_file, 'r', encoding='utf-8-sig') as infile, \
                 open(jsonl_path, 'w', encoding='utf-8') as outfile:
                
                reader = csv.DictReader(infile)
                cols = get_column_names(reader.fieldnames)
                
                required_keys = ['question', 'answer', 'predicted_answer', 'id']
                if not all(key in cols for key in required_keys):
                    print(f"\n[경고] {os.path.basename(csv_file)} 파일에 필수 컬럼이 없어 건너뜁니다.")
                    continue
                
                for row in reader:
                    # 표준화된 키로 새로운 딕셔너리 생성
                    clean_data = {
                        std_name: row.get(actual_name)
                        for std_name, actual_name in cols.items()
                    }
                    outfile.write(json.dumps(clean_data, ensure_ascii=False) + '\n')
        except Exception as e:
            print(f"\n[오류] {os.path.basename(csv_file)} 처리 중 오류 발생: {e}")
            
    print(f"\n✅ 변환 완료! '{OUTPUT_DIR}' 폴더를 확인하세요.")

if __name__ == "__main__":
    main()