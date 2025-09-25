import chromadb

def inspect_chroma_db():
    print("--- ChromaDB 직접 검사를 시작합니다 ---")
    
    try:
        # DB 파일이 저장된 폴더를 지정하여 클라이언트 연결
        client = chromadb.PersistentClient(path="./chroma_db")
        
        # LangChain이 기본적으로 사용하는 컬렉션 이름은 'langchain'
        collection = client.get_collection(name="langchain")
        
        # 1. DB에 저장된 총 문서 수 확인
        total_docs = collection.count()
        print(f"\n[검사 1] 총 저장된 문서 수: {total_docs} 개")
        if total_docs < 50: # 교수님 수가 50명 이상이므로, 이보다 적으면 일부 누락 의심
             print("⚠️ 경고: 예상보다 문서 수가 적습니다. 데이터 수집/저장 과정에 문제가 있었을 수 있습니다.")

        # 2. 메타데이터 필터로 '황보제민' 교수님 직접 조회
        print("\n[검사 2] 'professor_name: 황보제민' 필터로 직접 조회합니다...")
        results = collection.get(
            where={"professor_name": "황보제민"}
        )
        
        if results and results['ids']:
            print("✅ 성공: '황보제민' 교수님 데이터가 DB에 존재합니다.")
            print("   - ID:", results['ids'][0])
            print("   - 내용:", results['documents'][0][:100] + "...") # 내용 일부 출력
        else:
            print("❌ 실패: '황보제민' 교수님 데이터가 DB에 존재하지 않습니다.")
            print("   -> 원인: 데이터 수집/저장(`main.py`) 단계의 문제입니다.")
            
        # 3. (추가) 문서 내용 자체에서 '황보제민' 키워드 검색
        print("\n[검사 3] 문서 내용에 '황보제민'이 포함된 경우를 검색합니다...")
        content_results = collection.get(
            where_document={"$contains": "황보제민"}
        )
        if content_results and content_results['ids']:
             print(f"✅ 성공: 내용에 '황보제민'이 포함된 문서 {len(content_results['ids'])}개를 찾았습니다.")
        else:
             print("❌ 실패: 내용에 '황보제민'이 포함된 문서가 없습니다.")

    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        print("   './chroma_db' 폴더가 존재하지 않거나, 컬렉션('langchain')을 찾을 수 없습니다.")

if __name__ == "__main__":
    inspect_chroma_db()