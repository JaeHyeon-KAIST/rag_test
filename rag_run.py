import os
import time
from dotenv import load_dotenv
from rag_graph import build_graph
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.memory import MemorySaver
import uuid

def main():
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        print("에러: GROQ_API_KEY가 .env 파일에 설정되지 않았습니다.")
        return
    memory = MemorySaver()
    app = build_graph(checkpointer=memory)
    # app = build_graph()


    print("KAIST 기계공학과 교수 정보 RAG 시스템")
    print("질문을 입력하세요. (종료하려면 'exit' 또는 'quit' 입력)")

    # 각 대화 세션을 위한 고유 ID 생성
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        user_question = input("\n질문: ")
        if user_question.lower() in ["exit", "quit"]:
            print("시스템을 종료합니다.")
            break

        inputs = {"question": user_question, "num_steps": 0}
        total_start = time.perf_counter()
        
        # 스트림으로 실행하여 중간 과정을 볼 수 있음
        for output in app.stream(inputs, config=config, stream_mode="values"):
            # 각 노드가 완료될 때마다 상태 출력 (디버깅에 유용)
            print("---")
            print(output)
        
        final_snapshot = app.get_state(config)
        final_state_values = final_snapshot.values
        total_elapsed = time.perf_counter() - total_start
        print(f"\n[LOG] 총 처리 시간: {total_elapsed:.2f}s")
        
        if final_state_values and final_state_values.get("generation"):
            generation = final_state_values.get("generation")
            print("\n[최종 답변]")
            print(generation.answer)
            print("\n[출처]")
            for source in generation.sources:
                print(f"- {source}")
        else:
            print("\n죄송합니다. 여러 번 시도했지만 정확한 답변을 생성하는 데 실패했습니다.")

if __name__ == "__main__":
    main()
