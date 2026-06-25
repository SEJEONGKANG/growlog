"""
그로우로그 (GrowLog) - Streamlit 앱 (배포/실행 진입점)
실행:  streamlit run app.py
컨셉:  기억은 기록을 이기지 못한다
"""
import os
import json
from datetime import date, timedelta

import pandas as pd
import streamlit as st

import growlog as gl

st.set_page_config(page_title="그로우로그 GrowLog", page_icon="📓", layout="centered")
gl.init_db()


# --- OpenAI API Key 확보 (배포: Secrets / 로컬: 사이드바 입력) ---
def ensure_api_key() -> bool:
    if os.environ.get("OPENAI_API_KEY"):
        return True
    try:
        key = st.secrets["OPENAI_API_KEY"]
        if key:
            os.environ["OPENAI_API_KEY"] = key
            return True
    except Exception:
        pass
    with st.sidebar:
        st.markdown("### 🔑 설정")
        key = st.text_input("OpenAI API Key", type="password",
                            help="로컬 테스트용. 배포 시에는 Streamlit Secrets 사용 권장.")
        if key:
            os.environ["OPENAI_API_KEY"] = key
            return True
    return False


has_key = ensure_api_key()


# --- 데모 데이터 (스크린샷/체험용) ---
def seed_demo():
    samples = [
        (0, "오전에 알고리즘 문제를 2개 풀었다. DFS가 아직 헷갈려서 시간이 오래 걸렸다. "
            "저녁 러닝 3km 후엔 머리가 맑아졌다."),
        (1, "팀 회의에서 발표를 맡았는데 긴장해서 말이 빨라졌다. 끝나고 피드백은 괜찮았다. "
            "다음엔 스크립트를 미리 소리 내어 연습해야겠다."),
        (2, "책 '아주 작은 습관의 힘'을 30분 읽었다. 작은 습관이 쌓인다는 말이 와닿아 "
            "물 마시기 알림을 설정했다."),
        (5, "프로젝트 마감에 쫓겨 야근했다. 피곤하지만 핵심 기능을 완성해 뿌듯하다. "
            "수면이 부족하니 내일은 일찍 자야겠다."),
    ]
    for days_ago, text in samples:
        d = (date.today() - timedelta(days=days_ago)).isoformat()
        insight = gl.extract_insight(text)
        emb = gl.embed_text(text)
        gl.save_entry(d, text, insight, emb)


# --- 헤더 ---
st.title("📓 그로우로그 (GrowLog)")
st.caption("기억은 기록을 이기지 못한다 — 하루를 기록하고, 기록으로 성장하세요.")

with st.sidebar:
    st.markdown("---")
    if st.button("🧪 데모 데이터 채우기"):
        if not has_key:
            st.error("먼저 OpenAI API Key를 입력하세요.")
        else:
            with st.spinner("샘플 기록을 분석·저장 중..."):
                try:
                    seed_demo()
                    st.success("데모 기록 4건을 추가했습니다.")
                except Exception as e:
                    st.error(f"실패: {e}")

if not has_key:
    st.info("👈 사이드바에 OpenAI API Key를 입력하면 시작할 수 있어요.")

tab_write, tab_recall, tab_report = st.tabs(["✍️ 오늘 기록", "🔎 돌아보기", "📈 성장 리포트"])


# ============================ 탭1: 오늘 기록 ============================
with tab_write:
    st.subheader("오늘 하루를 자유롭게 적어보세요")
    entry_date = st.date_input("날짜", value=date.today())
    raw_text = st.text_area(
        "무슨 일이 있었나요? 무엇을 배웠고 어떤 기분이었나요?",
        height=160,
        placeholder="예) 오전에 회의 준비를 했고, 발표에서 긴장했지만 잘 끝냈다. 다음엔 미리 연습해야겠다.",
    )
    if st.button("기록하고 정리하기", type="primary", disabled=not has_key):
        if not raw_text.strip():
            st.warning("내용을 입력해 주세요.")
        else:
            with st.spinner("AI가 기록을 정리하는 중..."):
                try:
                    insight = gl.extract_insight(raw_text)
                    emb = gl.embed_text(raw_text)
                    gl.save_entry(entry_date.isoformat(), raw_text, insight, emb)
                    st.success("기록이 저장되고 자동으로 정리되었습니다!")

                    mood_emoji = {1: "😣", 2: "🙁", 3: "😐", 4: "🙂", 5: "😄"}
                    c1, c2 = st.columns([3, 1])
                    c1.markdown(f"**📝 요약** · {insight.summary}")
                    c2.metric("기분", f"{mood_emoji.get(insight.mood_score,'🙂')} {insight.mood}")

                    if insight.lessons:
                        st.markdown("**💡 배운 점**")
                        for x in insight.lessons:
                            st.markdown(f"- {x}")
                    if insight.actions:
                        st.markdown("**✅ 다음 실천**")
                        for x in insight.actions:
                            st.markdown(f"- {x}")
                    if insight.tags:
                        st.markdown("**🏷️ 태그** · " + "  ".join(f"`#{t}`" for t in insight.tags))
                except Exception as e:
                    st.error(f"오류: {e}")

    st.markdown("---")
    st.markdown("#### 📚 최근 기록")
    entries = gl.get_all_entries()
    if not entries:
        st.write("아직 기록이 없습니다. 첫 기록을 남겨보세요!")
    for e in entries[:5]:
        with st.expander(f"{e['entry_date']} · {e['summary']}"):
            st.write(e["raw_text"])
            tags = json.loads(e["tags"]) if e["tags"] else []
            if tags:
                st.markdown("  ".join(f"`#{t}`" for t in tags))


# ============================ 탭2: 돌아보기 ============================
with tab_recall:
    st.subheader("기록에게 물어보세요")
    st.caption("흐릿한 기억 대신, 실제 남긴 기록을 검색해 근거와 함께 답해줍니다.")
    question = st.text_input("질문",
                             placeholder="예) 내가 발표할 때 뭘 개선하기로 했지?")
    if st.button("기록에서 찾기", disabled=not has_key):
        entries = gl.get_all_entries()
        if not entries:
            st.warning("검색할 기록이 없습니다. 먼저 기록을 남기거나 데모 데이터를 채워주세요.")
        elif not question.strip():
            st.warning("질문을 입력해 주세요.")
        else:
            with st.spinner("기록을 검색하는 중..."):
                try:
                    q_emb = gl.embed_text(question)
                    found = gl.search_entries(q_emb, entries, top_k=4)
                    answer = gl.answer_question(question, found)
                    st.markdown("### 💬 답변")
                    st.write(answer)
                    with st.expander("🔍 근거가 된 기록 보기"):
                        for e in found:
                            st.markdown(f"**[{e['entry_date']}]** {e['raw_text']}")
                except Exception as e:
                    st.error(f"오류: {e}")


# ============================ 탭3: 성장 리포트 ============================
with tab_report:
    st.subheader("나의 성장 리포트")
    entries = gl.get_all_entries()

    if entries:
        df = pd.DataFrame([
            {"날짜": e["entry_date"], "기분점수": e["mood_score"] or 3}
            for e in entries
        ]).sort_values("날짜")
        st.markdown("**📊 감정 추이**")
        st.line_chart(df.set_index("날짜")["기분점수"])

        # 태그 빈도
        from collections import Counter
        cnt = Counter()
        for e in entries:
            for t in (json.loads(e["tags"]) if e["tags"] else []):
                cnt[t] += 1
        if cnt:
            top = ", ".join(f"#{t}({n})" for t, n in cnt.most_common(8))
            st.markdown(f"**🏷️ 자주 등장한 주제** · {top}")

    if st.button("AI 성장 리포트 생성", type="primary", disabled=not has_key):
        if not entries:
            st.warning("기록이 없습니다.")
        else:
            with st.spinner("기록을 종합 분석하는 중..."):
                try:
                    report = gl.growth_report(entries)
                    st.markdown("### 🌱 분석 결과")
                    st.write(report)
                except Exception as e:
                    st.error(f"오류: {e}")
