from web import get_professor_details
from data_loader import process_and_split_data
from vector_store import create_and_store_embeddings

def main():
    """RAG 데이터 준비 파이프라인을 실행하는 메인 함수."""
    
    # 1단계: 웹사이트에서 교수 정보 스크래핑
    print("===== 1단계: 데이터 스크래핑 시작 =====")
    professors_data = get_professor_details()
    
    if not professors_data:
        print("스크래핑된 데이터가 없습니다. 프로세스를 종료합니다.")
        return
    
    print(f"\n스크래핑 완료. 총 {len(professors_data)}명의 교수 정보를 가져왔습니다.")
    
    # 2단계: 데이터 처리 및 텍스트 분할
    print("\n===== 2단계: 데이터 처리 및 분할 시작 =====")
    split_docs = process_and_split_data(professors_data)
    
    # 3단계: 임베딩 생성 및 ChromaDB에 저장
    print("\n===== 3단계: 임베딩 및 DB 저장 시작 =====")
    create_and_store_embeddings(split_docs)
    
    print("\n===== 모든 작업이 완료되었습니다. =====")

if __name__ == '__main__':
    main()