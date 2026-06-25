"""
그로우로그 (GrowLog) - 핵심 로직 모듈
컨셉: "기억은 기록을 이기지 못한다"

- 하루 기록을 LLM으로 자동 구조화(요약/배운점/감정/태그/실천)
- 임베딩 기반 검색으로 '기록'을 근거로 질문에 답변(회고)
- 누적 기록으로 성장 리포트 생성

Streamlit에 의존하지 않도록 분리하여 단독 테스트가 가능하게 작성.
LangChain/OpenAI는 호출 시점에 lazy import (테스트 시 키 없이도 모듈 import 가능).
"""
import os
import json
import math
import sqlite3
from datetime import datetime
from typing import List, Dict, Any

from pydantic import BaseModel, Field

DB_PATH = os.environ.get("GROWLOG_DB", "growlog.db")


# ---------------------------------------------------------------------------
# 1) 구조화 데이터 모델 (LLM이 이 형태로 출력)
# ---------------------------------------------------------------------------
class Insight(BaseModel):
    summary: str = Field(description="하루를 한 문장으로 요약")
    lessons: List[str] = Field(description="배운 점 / 깨달음 목록")
    mood: str = Field(description="감정 상태 한 단어 (예: 뿌듯함, 지침, 평온)")
    mood_score: int = Field(description="1~5 기분 점수 (1 나쁨 ~ 5 좋음)")
    tags: List[str] = Field(description="핵심 키워드 태그 3~5개")
    actions: List[str] = Field(description="다음에 실천할 일 목록")


# ---------------------------------------------------------------------------
# 2) 데이터베이스 (SQLite) - 기록 영속화
# ---------------------------------------------------------------------------
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entries (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_date  TEXT NOT NULL,
                raw_text    TEXT NOT NULL,
                summary     TEXT,
                lessons     TEXT,
                mood        TEXT,
                mood_score  INTEGER,
                tags        TEXT,
                actions     TEXT,
                embedding   TEXT,
                created_at  TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def save_entry(entry_date: str, raw_text: str, insight: Insight, embedding: List[float]):
    conn = get_conn()
    try:
        conn.execute(
            """INSERT INTO entries
               (entry_date, raw_text, summary, lessons, mood, mood_score,
                tags, actions, embedding, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                entry_date,
                raw_text,
                insight.summary,
                json.dumps(insight.lessons, ensure_ascii=False),
                insight.mood,
                insight.mood_score,
                json.dumps(insight.tags, ensure_ascii=False),
                json.dumps(insight.actions, ensure_ascii=False),
                json.dumps(embedding),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_all_entries() -> List[Dict[str, Any]]:
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM entries ORDER BY entry_date DESC, id DESC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 3) 임베딩 기반 검색 (기억이 아닌 '기록'에서 근거 찾기)
# ---------------------------------------------------------------------------
def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def search_entries(query_embedding: List[float],
                   entries: List[Dict[str, Any]],
                   top_k: int = 5) -> List[Dict[str, Any]]:
    """질문과 가장 유사한 과거 기록 top_k개를 반환."""
    scored = []
    for e in entries:
        raw = e.get("embedding")
        emb = json.loads(raw) if raw else []
        if emb:
            scored.append((cosine_similarity(query_embedding, emb), e))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [e for _, e in scored[:top_k]]


# ---------------------------------------------------------------------------
# 4) LLM / 임베딩 (lazy import) - LangChain + OpenAI
# ---------------------------------------------------------------------------
def get_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def get_embedder():
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model="text-embedding-3-small")


def embed_text(text: str) -> List[float]:
    return get_embedder().embed_query(text)


def extract_insight(text: str) -> Insight:
    """하루 기록을 구조화된 Insight로 추출."""
    from langchain_core.prompts import ChatPromptTemplate
    llm = get_llm().with_structured_output(Insight)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "너는 사용자의 하루 기록을 분석해 구조화하는 비서야. 모든 항목을 한국어로 작성해."),
        ("human", "다음 하루 기록을 분석해줘:\n\n{text}"),
    ])
    chain = prompt | llm
    return chain.invoke({"text": text})


def answer_question(question: str, retrieved: List[Dict[str, Any]]) -> str:
    """검색된 '기록'만을 근거로 회고 질문에 답변 (지어내기 금지)."""
    from langchain_core.prompts import ChatPromptTemplate
    llm = get_llm()
    context = "\n\n".join(
        f"[{e['entry_date']}] {e['raw_text']}\n(요약: {e['summary']})"
        for e in retrieved
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "너는 사용자의 '기록'을 근거로만 답하는 회고 비서야. "
         "아래 기록에 없는 내용은 절대 지어내지 말고 '기록에 없습니다'라고 답해. "
         "기억이 아니라 기록을 근거로 답한다. 답변에는 근거가 된 날짜를 함께 언급해."),
        ("human", "내 과거 기록:\n{context}\n\n질문: {question}"),
    ])
    chain = prompt | llm
    return chain.invoke(
        {"context": context or "(기록 없음)", "question": question}
    ).content


def growth_report(entries: List[Dict[str, Any]]) -> str:
    """누적 기록을 보고 성장 리포트 생성."""
    from langchain_core.prompts import ChatPromptTemplate
    llm = get_llm()
    lines = [
        f"[{e['entry_date']}] 기분{e['mood_score']}({e['mood']}) / "
        f"{e['summary']} / 태그:{e['tags']}"
        for e in entries
    ]
    data = "\n".join(lines)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "너는 따뜻하지만 솔직한 성장 코치야. 사용자의 기록들을 보고 "
         "(1) 반복되는 패턴 (2) 성장한 점 (3) 감정 추이 (4) 다음 주 제안 "
         "네 가지를 한국어로 간결하게 정리해."),
        ("human", "기록 모음:\n{data}"),
    ])
    chain = prompt | llm
    return chain.invoke({"data": data or "(기록 없음)"}).content
