from langchain_chroma import Chroma
from embedding_utils import MODEL_NAME, get_embeddings

def create_and_store_embeddings(split_docs: list):
    """분할된 문서를 임베딩하고 ChromaDB에 저장하는 함수."""
    
    # --- 수정된 부분: 모델 이름 변경 ---
    # ONNX를 지원하는 'optimum' 라이브러리가 설치되어 있으면,
    # sentence-transformers가 자동으로 ONNX 런타임을 사용하여 모델을 실행함.
    model_name = MODEL_NAME
    
    print(f"\n임베딩 모델 '{model_name}'을(를) 로드합니다...")

    embeddings = get_embeddings()
    
    print("\n임베딩을 생성하고 ChromaDB에 저장합니다...")
    vectorstore = Chroma.from_documents(
        documents=split_docs, 
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    print(f"\n✅ 성공: 총 {len(split_docs)}개의 청크가 './chroma_db' 폴더에 성공적으로 저장되었습니다.")
