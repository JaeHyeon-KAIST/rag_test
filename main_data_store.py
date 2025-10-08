import json
from pathlib import Path

from data_loader import process_and_split_data
from vector_store import create_and_store_embeddings


DATA_FILE = Path(__file__).with_name("n7_professor_lectures.json")


def load_professor_data_from_json(data_path: Path) -> list:
    """JSON 파일에서 교수 및 강의 데이터를 읽어 리스트 형태로 반환."""

    try:
        with data_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError:
        print(f"데이터 파일을 찾을 수 없습니다: {data_path}")
        return []
    except json.JSONDecodeError as exc:
        print(f"JSON 파싱 중 오류가 발생했습니다: {exc}")
        return []

    if not isinstance(data, list):
        print("JSON 파일 형식이 올바르지 않습니다. 리스트 형태여야 합니다.")
        return []

    print(f"\nJSON 로드 완료. 총 {len(data)}개의 항목을 가져왔습니다.")
    return data


def main():
    """RAG 데이터 준비 파이프라인을 실행하는 메인 함수."""

    # 1단계: JSON 데이터 로드
    print("===== 1단계: JSON 데이터 로드 시작 =====")
    professors_data = load_professor_data_from_json(DATA_FILE)

    if not professors_data:
        print("JSON 데이터가 없습니다. 프로세스를 종료합니다.")
        return

    # 2단계: 데이터 처리 및 텍스트 분할
    print("\n===== 2단계: 데이터 처리 및 분할 시작 =====")
    split_docs = process_and_split_data(professors_data)

    # 3단계: 임베딩 생성 및 ChromaDB에 저장
    print("\n===== 3단계: 임베딩 및 DB 저장 시작 =====")
    create_and_store_embeddings(split_docs)

    print("\n===== 모든 작업이 완료되었습니다. =====")


if __name__ == "__main__":
    main()
