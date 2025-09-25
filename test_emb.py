from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from device_utils import get_torch_device

def test_retrieval_performance(model_name, query):
    print(f"\n--- '{model_name}' 모델로 검색 성능 테스트 ---")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": get_torch_device()},
            encode_kwargs={'normalize_embeddings': True}
        )
        vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
        
        results = vectorstore.similarity_search(query, k=3)
        
        print(f"'{query}'에 대한 검색 결과:")
        if not results:
            print("-> 검색 결과 없음.")
            return

        for i, doc in enumerate(results):
            print(f"  {i+1}. [유사도 상위 문서] 교수: {doc.metadata.get('professor_name', 'N/A')}")
            # print(f"     {doc.page_content[:100].replace('\n', ' ')}...")
            
    except Exception as e:
        print(f"-> 테스트 중 오류 발생: {e}")

if __name__ == "__main__":
    # DB를 새로 생성한 모델로 테스트
    new_model = "nlpai-lab/KoE5"
    
    test_retrieval_performance(new_model, "황보제민")
    test_retrieval_performance(new_model, "강준상")
    test_retrieval_performance(new_model, "로봇 연구하는 교수님")
