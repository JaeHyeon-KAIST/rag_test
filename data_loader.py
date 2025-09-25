from langchain_core.documents import Document

def process_and_split_data(professors_data: list) -> list:
    """
    스크래핑한 데이터를 Document 객체로 변환합니다. 텍스트 분할을 하지 않고 '교수 1명 = 문서 1개'
    """
    
    documents = []
    for prof_data in professors_data:
        # 딕셔너리를 하나의 문자열로 변환
        page_content = ""
        for key, value in prof_data.items():
            page_content += f"{key}: {value}\n"
        
        # Document 객체 생성 (metadata에 교수 이름을 저장하여 출처 명시)
        doc = Document(
            page_content=page_content.strip(),
            metadata={"professor_name": prof_data.get("교수", "N/A")}
        )
        documents.append(doc)
    
    # text_splitter = RecursiveCharacterTextSplitter(...)
    # split_docs = text_splitter.split_documents(documents)
    
    print(f"\n✅ 총 {len(documents)}개의 문서를 생성했습니다. (문서 분할 없음)")
    
    # 분할하지 않은 원본 문서를 그대로 반환
    return documents