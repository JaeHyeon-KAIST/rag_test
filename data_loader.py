from langchain_core.documents import Document


def _format_value(key: str, value) -> list[str]:
    """중첩 구조를 사람이 읽을 수 있는 문자열 리스트로 변환."""

    if value is None or value == "":
        return []

    if isinstance(value, dict):
        lines = [f"{key}: "]
        for sub_key, sub_value in value.items():
            if sub_value in (None, ""):
                continue
            lines.append(f"  - {sub_key}: {sub_value}")
        return lines

    if isinstance(value, list):
        joined = ", ".join(str(item) for item in value if item not in (None, ""))
        return [f"{key}: {joined}"] if joined else []

    return [f"{key}: {value}"]


def process_and_split_data(entries: list) -> list:
    """JSON에서 로드한 항목을 Document 리스트로 변환. 항목 1개 = 문서 1개."""

    documents = []

    for entry in entries:
        content_lines = []
        for key, value in entry.items():
            content_lines.extend(_format_value(key, value))

        metadata_keys = [
            "type",
            "prof_name",
            "lecture_name",
            "lecture_time",
            "building",
            "room",
        ]
        metadata = {k: entry[k] for k in metadata_keys if entry.get(k)}

        doc = Document(
            page_content="\n".join(content_lines).strip(),
            metadata=metadata,
        )
        documents.append(doc)

    print(f"\n✅ 총 {len(documents)}개의 문서를 생성했습니다. (JSON 항목 기준)")

    return documents
