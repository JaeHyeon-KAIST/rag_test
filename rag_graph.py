import time
from pydantic import BaseModel, Field
from typing import List, TypedDict, Literal
from langchain_core.output_parsers import PydanticOutputParser, JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END
from langchain.chains.query_constructor.base import AttributeInfo
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from embedding_utils import get_embeddings


# --- Pydantic 모델 정의 ---
class Answer(BaseModel):
    answer: str = Field(description="사용자의 질문에 대한 명확하고 상세한 답변.")
    sources: List[str] = Field(
        description="답변의 근거가 된 교수님의 이름 또는 웹사이트 URL 리스트."
    )


class RelevanceGrade(BaseModel):
    decision: Literal["sufficient", "insufficient", "irrelevant"] = Field(
        description="""문서가 질문에 완벽히 답하기에 충분하면 'sufficient', 
        정보가 부족하거나 부분적이면 'insufficient', 
        완전히 관련 없는 내용이면 'irrelevant'."""
    )


class GroundingGrade(BaseModel):
    is_grounded: Literal["yes", "no"] = Field(
        description="답변이 제공된 문서 내용에 기반하면 'yes', 그렇지 않으면 'no'."
    )


class RewrittenQuery(BaseModel):
    rewritten_question: str = Field(
        description="더 나은 검색 결과를 얻기 위해 재작성된 명확한 질문."
    )


# --- 그래프 상태 정의 ---
class ExtendedGraphState(TypedDict):
    question: str
    documents: List[str]
    generation: Answer
    num_steps: int
    relevance_decision: str
    grounding_decision: str


# --- 노드(기능) 정의 ---
def retrieve(state: ExtendedGraphState):
    print("--- 1. 문서 검색 (Vectorstore) ---")
    question = state["question"]
    embeddings = get_embeddings()
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

    # print("[LOG] 쿼리 벡터화 시작")
    # start_vec = time.perf_counter()
    # query_vector = embeddings.embed_query(question)
    # vec_elapsed = time.perf_counter() - start_vec
    # print(f"[LOG] 쿼리 벡터화 완료 ({vec_elapsed:.2f}s)")

    print("[LOG] 문서 검색 시작")
    start_search = time.perf_counter()
    # try:
    #     documents = vectorstore.similarity_search_by_vector(query_vector, k=3)
    # except AttributeError:
    #     documents = vectorstore.similarity_search(question, k=3)

    # metadata_field_info = [
    #     AttributeInfo(
    #         name="professor_name",
    #         description="KAIST 기계공학과 소속 교수의 이름. 예를 들어, 사용자가 '김미소 교수님'을 언급하면 '김미소'를 이 필터 값으로 사용해야 한다.",
    #         type="string",
    #     ),
    # ]
    # document_content_description = "KAIST 기계공학과 교수님의 연구 분야, 이메일, 연구실, 최종 학위 등 상세 정보"
    # llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)

    # retriever = SelfQueryRetriever.from_llm(
    #     llm,
    #     vectorstore,
    #     document_content_description,
    #     metadata_field_info,
    #     verbose=True
    # )
    # retriever = vectorstore.as_retriever(search_kwargs={'k': 3})
    # documents = retriever.invoke(question)
    all_docs = vectorstore.get()["documents"]

    # 1. 키워드 검색기 (BM25) 초기화
    bm25_retriever = BM25Retriever.from_texts(all_docs)
    bm25_retriever.k = 3

    # # 2. 벡터 검색기 초기화
    vector_retriever = vectorstore.as_retriever(search_k=3)

    # # 3. 두 검색기를 결합하는 EnsembleRetriever
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],  # 두 검색 결과의 중요도를 동일하게 설정
    )

    documents = ensemble_retriever.invoke(question)
    search_elapsed = time.perf_counter() - start_search
    print(f"-> {len(documents)}개의 문서를 찾았습니다.")
    print(f"[LOG] 문서 검색 완료 ({search_elapsed:.2f}s)")
    return {
        "documents": documents,
        "question": question,
        "num_steps": state.get("num_steps", 0) + 1,
    }


def grade_retrieval_relevance(state: ExtendedGraphState):
    print("--- 2. 문서 관련성/충분성 평가 ---")
    question, documents = state["question"], state["documents"]
    print("[LOG] 관련성 평가 시작")
    start = time.perf_counter()
    if not documents:
        print("-> 평가: 문서 없음. 웹 검색이 필요합니다.")
        return {"documents": [], "relevance_decision": "irrelevant"}
    llm_wos = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)
    llm = llm_wos.with_structured_output(RelevanceGrade)
    parser = JsonOutputParser(pydantic_object=RelevanceGrade)
    prompt = PromptTemplate(
        template="""당신은 검색된 문서가 사용자의 질문에 답을 할 수 있는지 3가지 등급으로 판단하는 평가자입니다.
        - 'sufficient': 문서만으로 질문에 완벽하고 충분하게 답할 수 있음.
        - 'insufficient': 문서가 질문의 일부에만 답하거나, 정보가 부족하여 웹 검색으로 보충해야 함.
        - 'irrelevant': 문서가 질문과 전혀 관련 없는 내용임.

        질문: {question}
        검색된 문서: {documents}
        출력 형식: {format_instructions}""",
        input_variables=["question", "documents"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    chain = prompt | llm
    grade = chain.invoke({"question": question, "documents": documents})
    elapsed = time.perf_counter() - start
    print(f"[LOG] 관련성 평가 완료 ({elapsed:.2f}s)")
    decision = grade.decision
    print(f"-> 평가: {decision}")
    if decision == "irrelevant":
        return {"documents": [], "relevance_decision": decision}
    else:
        return {"documents": documents, "relevance_decision": decision}


def web_search(state: ExtendedGraphState):
    print("--- 2a. 웹 검색으로 정보 보강/생성 ---")
    question, documents = state["question"], state["documents"]
    print("[LOG] 웹 검색 시작")
    search_tool = DuckDuckGoSearchRun()
    start = time.perf_counter()
    web_results = search_tool.invoke(question)
    elapsed = time.perf_counter() - start
    print(f"[LOG] 웹 검색 완료 ({elapsed:.2f}s)")
    from langchain_core.documents import Document

    web_doc = Document(page_content=web_results, metadata={"source": "web_search"})
    documents.append(web_doc)
    return {"documents": documents}


def generate(state: ExtendedGraphState):
    print("--- 3. LLM 답변 생성 ---")
    question, documents = state["question"], state["documents"]
    print("[LOG] 답변 생성 시작")
    parser = PydanticOutputParser(pydantic_object=Answer)
    llm_wos = ChatGroq(model_name="openai/gpt-oss-120b", temperature=0)
    llm = llm_wos.with_structured_output(Answer)
    template = """당신은 KAIST 기계공학과 교수, 연구실, 건물 정보 및 웹 검색 전문가입니다. 아래의 검색된 정보를 바탕으로 사용자의 질문에 대해 명확하고 상세하게 답변하세요.
    답변은 반드시 검색된 정보에 근거해야 하며, 각 답변의 출처(교수님 이름 또는 웹사이트 URL)를 명시해야 합니다.

    검색된 정보: {context}
    질문: {question}
    출력 형식: {format_instructions}"""
    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    chain = prompt | llm
    start = time.perf_counter()
    generation = chain.invoke({"context": documents, "question": question})
    elapsed = time.perf_counter() - start
    print(f"[LOG] 답변 생성 완료 ({elapsed:.2f}s)")
    return {"generation": generation}


def grade_generation_grounding(state: ExtendedGraphState):
    print("--- 4. 답변 기반(Grounding) 평가 ---")
    question, documents, generation = (
        state["question"],
        state["documents"],
        state["generation"],
    )
    print("[LOG] 답변 검증 시작")
    llm_wos = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)
    llm = llm_wos.with_structured_output(GroundingGrade)
    parser = JsonOutputParser(pydantic_object=GroundingGrade)
    prompt = PromptTemplate(
        template="""당신은 생성된 답변이 제공된 문서 내용에 기반하는지 엄격하게 평가하는 평가자입니다.
        '정보가 없다'는 식의 답변도 평가해야 합니다.

        ## 평가 기준:
        1. 답변이 문서에 언급된 사실과 일치하면 'yes'입니다.
        2. 답변이 '정보를 찾을 수 없다'고 말하고, 실제로 문서에도 해당 정보가 없다면, 이것 역시 사실에 기반한 것이므로 'yes'입니다.
        3. 답변이 문서에 없는 내용을 꾸며내거나, 문서의 내용과 명백히 다르다면 'no'입니다.

        ## 제공된 문서:
        {documents}
        
        ## 생성된 답변:
        {generation}
        
        출력 형식: {format_instructions}""",
        input_variables=["documents", "generation"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    chain = prompt | llm
    start = time.perf_counter()
    grade = chain.invoke({"documents": documents, "generation": generation.answer})
    elapsed = time.perf_counter() - start
    print(f"[LOG] 답변 검증 완료 ({elapsed:.2f}s)")
    decision = "grounded" if grade.is_grounded == "yes" else "not_grounded"
    print(
        f"-> 평가: 답변이 문서에 기반함 ({'성공' if decision == 'grounded' else '실패'})."
    )
    return {"grounding_decision": decision}


def rewrite_query(state: ExtendedGraphState):
    print("--- 4a. 쿼리 재작성 ---")
    question = state["question"]
    print("[LOG] 쿼리 재작성 시작")
    llm_wos = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)
    llm = llm_wos.with_structured_output(RewrittenQuery)
    parser = JsonOutputParser(pydantic_object=RewrittenQuery)
    prompt = PromptTemplate(
        template="""당신은 사용자 질문을 더 나은 검색 결과가 나오도록 재작성하는 쿼리 전문가입니다.
        기존 질문의 핵심 의도는 유지하면서, 더 명확하고 검색에 용이한 형태로 바꾸세요.
        입력된 질문이 이미 충분히 명확하더라도, 검색에 더 적합한 형태로 사소하게라도 수정해야 합니다.

        ## 예시:
        기존 질문: 7101호 교수님
        재작성된 질문: KAIST 기계공학과 7101호 연구실을 사용하는 교수는 누구인가?

        ## 이제 이 질문을 재작성하세요:
        기존 질문: {question}
                            
        출력 형식: {format_instructions}""",
        input_variables=["question"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    chain = prompt | llm
    start = time.perf_counter()
    rewritten = chain.invoke({"question": question})
    elapsed = time.perf_counter() - start
    print(f"[LOG] 쿼리 재작성 완료 ({elapsed:.2f}s)")
    print(f"-> 재작성된 질문: {rewritten.rewritten_question}")
    return {"question": rewritten.rewritten_question}


def decide_after_retrieval(state: ExtendedGraphState):
    """
    문서 평가 결과에 따라 3-way 분기를 결정하는 함수.
    - sufficient: 바로 generate로 이동
    - insufficient / irrelevant: web_search로 이동
    """
    decision = state.get("relevance_decision")
    if decision == "sufficient":
        print("-> 경로 결정: 정보 충분. 답변 생성으로 바로 이동합니다.")
        return "generate"
    else:  # "insufficient" 또는 "irrelevant"
        print(f"-> 경로 결정: 정보 {decision}. 웹 검색으로 이동합니다.")
        return "web_search"


def decide_after_generation(state: ExtendedGraphState):
    """답변 평가 결과에 따라 재작성할지 종료할지 결정하는 함수."""
    if state.get("num_steps", 0) > 3:
        print("-> 최대 재시도 횟수 초과. 종료합니다.")
        return "end"

    decision = state.get("grounding_decision")
    if decision == "grounded":
        return "end"
    else:  # "not_grounded"
        return "rewrite"


# --- 그래프 생성 ---
def build_graph(checkpointer=None):
    workflow = StateGraph(ExtendedGraphState)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_retrieval_relevance", grade_retrieval_relevance)
    workflow.add_node("web_search", web_search)
    workflow.add_node("generate", generate)
    workflow.add_node("grade_generation_grounding", grade_generation_grounding)
    workflow.add_node("rewrite_query", rewrite_query)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_retrieval_relevance")
    workflow.add_conditional_edges(
        "grade_retrieval_relevance",
        decide_after_retrieval,
        {"web_search": "web_search", "generate": "generate"},
    )
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", "grade_generation_grounding")
    workflow.add_conditional_edges(
        "grade_generation_grounding",
        decide_after_generation,
        {"rewrite": "rewrite_query", "end": END},
    )
    workflow.add_edge("rewrite_query", "retrieve")
    if checkpointer:
        return workflow.compile(checkpointer=checkpointer)
    else:
        return workflow.compile()
