from rag_graph import build_graph

def main():
    app = build_graph()
    
    try:
        image_bytes = app.get_graph().draw_png()
        with open("rag_graph_visualization.png", "wb") as f:
            f.write(image_bytes)
        print("✅ 그래프 시각화 이미지 'rag_graph_visualization.png'가 생성되었습니다.")
    except Exception as e:
        print(f"❌ 시각화 실패: {e}")
        print("Graphviz가 시스템에 설치되어 있는지 확인하세요. (예: sudo apt-get install graphviz)")

if __name__ == "__main__":
    main()
