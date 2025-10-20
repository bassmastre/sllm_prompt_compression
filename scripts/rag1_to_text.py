# preprocess_rag1_to_text.py
# rag1.jsonl의 {commentary, keyword, reference_rules}를 하나의 text로 병합해 rag1_text.jsonl 생성

import os
import json
import argparse
import unicodedata

INPUT_PATH  = "C:/Users/DBLAB/leg_rag/data/processed/rag1.jsonl"
OUTPUT_PATH = "C:/Users/DBLAB/leg_rag/data/processed/rag1_text.jsonl"

def to_str_list(v):
    """값이 리스트/문자열/None 어떤 형태든 문자열 리스트로 정규화."""
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    s = str(v).strip()
    if not s:
        return []
    # 쉼표/세미콜론 구분 허용
    parts = [p.strip() for p in s.replace(";", ",").split(",")]
    # 쉼표가 정말 의미일 수도 있으므로 너무 쪼개기 싫다면 위 3줄을 지우고 [s]로 두세요.
    return [p for p in parts if p]

def normalize(s: str) -> str:
    """공백 정리 + 유니코드 정규화(NFKC)."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    # 줄 단위 트림 + 다중 공백 축소
    lines = [ln.strip() for ln in s.splitlines()]
    s = "\n".join([ " ".join(ln.split()) for ln in lines if ln ])
    return s.strip()

def build_text(commentary, keywords, rules):
    """하나의 text로 병합. 태그를 유지해 모델이 구조를 인지하게 함."""
    parts = []
    if commentary:
        parts.append(commentary)
    if keywords:
        parts.append("[키워드] " + ", ".join(keywords))
    if rules:
        parts.append("[관련조문] " + ", ".join(rules))
    return "\n".join(parts).strip()

def main(input_path=INPUT_PATH, output_path=OUTPUT_PATH, keep_original=True):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    n_in, n_out = 0, 0
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            n_in += 1

            commentary = normalize(obj.get("commentary", ""))
            keywords   = to_str_list(obj.get("keyword"))
            rules      = to_str_list(obj.get("reference_rules"))

            text = build_text(commentary, keywords, rules)
            if not text:
                # commentary/keyword/rules가 모두 비면 skip
                continue

            out_obj = {
                "id": obj.get("id", n_in - 1),
                "commentary": text
            }

            fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
            n_out += 1

    print(f"완료: 입력 {n_in}건 → 출력 {n_out}건")
    print(f"생성 파일: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=INPUT_PATH, help="입력 jsonl 경로 (rag1.jsonl)")
    parser.add_argument("--output", default=OUTPUT_PATH, help="출력 jsonl 경로 (rag1_text.jsonl)")
    parser.add_argument("--keep_original", action="store_true",
                        help="원본 필드(commentary/keyword/reference_rules)도 함께 보존")
    args = parser.parse_args()
    main(args.input, args.output, keep_original=args.keep_original)
