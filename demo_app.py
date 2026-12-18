"""
개인정보 보호 첨삭 도우미 — Gradio(그라디오) 웹 데모
모든 처리는 이 컴퓨터 안에서만 이루어지고, 외부로 아무것도 보내지 않는다.

흐름: ① 개인정보 찾기 → ② 가릴 항목 고르기 → ③ 가명 처리 → (사용자가 AI에 붙여넣어 첨삭) → ④ 답변 복원

설치: pip install gradio
실행: python demo_app.py --model out/stage2_roberta_v2/best
      → 터미널에 나오는 주소(http://127.0.0.1:7860)를 브라우저로 열기
노트북(GPU 없음)에서도 실행됩니다: 모델 폴더(out/stage2_roberta_v2/best)만 복사해 가면 됨
"""
import argparse
import re
import time

import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from pipeline import detect_with_unsure, has_batchim

KOR = {"NAME": "이름", "ORG": "기관", "LOC": "장소", "DATE": "날짜", "PHONE": "전화번호", "EMAIL": "이메일", "SID": "학번",
       "RRN": "주민번호", "ACCOUNT": "계좌번호"}
KOR2TYPE = {v: k for k, v in KOR.items()}
DIRECT = ["이름", "전화번호", "이메일", "학번", "주민번호", "계좌번호"]          # 직접 식별자: 기본으로 가림
INDIRECT = ["기관", "장소", "날짜"]                      # 간접 식별자: 사용자가 선택

INSTRUCTION = ("[요청] 아래 글의 [이름_1], [기관_1] 같은 대괄호 표시는 개인정보를 가린 것입니다. "
               "표시는 바꾸거나 지우지 말고 그대로 둔 채로 첨삭해 주세요.\n\n")

EXAMPLE = ("저는 가람대학교 AI융합학과 3학년 김서진입니다. 2026년 여름 네이버에서 인턴을 했고, "
           "팀장이었던 김민준 선배와 함께 대전역 근처 사무실에서 데이터 정제 업무를 맡았습니다. "
           "서진이 덕분에 일이 한결 수월했다는 말을 들었을 때 정말 보람을 느꼈습니다. "
           "연락처는 010-1234-5678, 이메일은 seojin@example.com, 학번은 20231234입니다.")


# ---------------------------------------------------------------
# 디자인: 발표 자료와 같은 '형광펜' 컨셉 (흰 바탕 · 남색 글씨 · 연보라 형광펜)
# 색을 바꾸고 싶으면 아래 값만 고치면 됩니다.
# ---------------------------------------------------------------
INK = "#171a33"        # 글씨
ACCENT = "#3434c8"     # 버튼·강조
PEN = "#c9ccf7"        # 기본 형광펜
COLOR_MAP = {          # 종류별 형광펜 색
    "이름": "#c9ccf7", "기관": "#bfe3ff", "장소": "#c8f0d8", "날짜": "#e6e6ef",
    "전화번호": "#ffd6e7", "이메일": "#ffe1c7", "학번": "#ddd0ff",
    "주민번호": "#ffc9c9", "계좌번호": "#ffc9c9", "확인 필요": "#fff1a8",
}
CSS = f"""
.gradio-container {{max-width: 1180px !important; margin: auto; font-family: 'Noto Sans KR', system-ui, sans-serif; color: {INK};}}
#hero h1 {{font-size: 34px; font-weight: 900; letter-spacing: -0.5px; margin: 8px 0 4px; color: {INK};}}
#hero h1 mark {{background: linear-gradient(transparent 55%, {PEN} 55%); color: inherit; padding: 0 2px;}}
#hero p {{font-size: 16px; color: #5a5f80; margin: 0;}}
.step h3 {{font-size: 19px; font-weight: 800; color: {INK}; margin: 18px 0 6px;}}
button.primary {{background: {ACCENT} !important; border-color: {ACCENT} !important; font-weight: 700;}}
footer {{display: none !important;}}
"""


def make_theme():
    try:
        return gr.themes.Soft(primary_hue="indigo", neutral_hue="slate",
                              font=[gr.themes.GoogleFont("Noto Sans KR"), "system-ui", "sans-serif"])
    except Exception:
        return None


def launch(demo):
    """Gradio 버전에 따라 테마·CSS를 넣는 위치가 달라서 둘 다 시도"""
    import inspect
    kw = {}
    if "css" in inspect.signature(demo.launch).parameters:
        kw = {"css": CSS, "theme": make_theme()}
    demo.launch(**kw)


# ---------------------------------------------------------------
# 가명 처리 / 복원
# ---------------------------------------------------------------
SURNAMES = set("김이박최정강조윤장임한오서신권황안송류홍전고문양손배백허남심노하곽성차주우구민유진지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예봉경")


def link_names(names):
    """성 없는 이름 → 같은 사람인 성 있는 이름 찾기.
    문서에 '○서진'이 한 명뿐이면 묶고, 김서진·이서진처럼 여럿이면 묶지 않고 '확인 필요'로 표시."""
    full = [n for n in names if len(n) >= 3 and n[0] in SURNAMES]
    link, ambiguous = {}, {}
    for n in names:
        if n in full:
            continue
        cands = [f for f in full if f[1:] == n]
        if len(cands) == 1:
            link[n] = cands[0]
        elif len(cands) > 1:
            ambiguous[n] = cands
    return link, ambiguous


def pseudonymize(text, spans, chosen_keys, override=None):
    """같은 값(같은 사람)은 항상 같은 가명으로: 김서진·서진 → [이름_1]
    override: 사용자가 대응표에서 직접 고친 가명 {'서진 (이름)': '[이름_2]', ...}"""
    entries = []
    for sp in sorted(spans):
        s, e, t = sp[:3]
        key = f"{text[s:e]} ({KOR[t]})"
        if key in chosen_keys:
            entries.append((s, e, t, text[s:e], key))

    names = list(dict.fromkeys(v for _, _, t, v, _ in entries if t == "NAME"))
    link, ambiguous = link_names(names)

    mapping, counters, notes = {}, {}, {}
    # 성 있는 이름부터 번호를 매겨야 '서진'이 '김서진'의 번호를 따라갈 수 있다
    order = sorted(entries, key=lambda x: (x[2] == "NAME" and x[3] in link, x[0]))
    for s, e, t, v, key in order:
        if key in mapping:
            continue
        if override and key in override and override[key].strip():
            mapping[key] = override[key].strip()
            continue
        if t == "NAME" and v in link:
            mapping[key] = mapping[f"{link[v]} (이름)"]
            notes[key] = f"{link[v]}{'과' if has_batchim(link[v][-1]) else '와'} 같은 사람으로 자동 연결"
            continue
        counters[t] = counters.get(t, 0) + 1
        mapping[key] = f"[{KOR[t]}_{counters[t]}]"
        if t == "NAME" and v in ambiguous:
            notes[key] = "⚠️ " + "/".join(ambiguous[v]) + " 중 누구? 가명 칸을 고쳐 주세요"

    masked = text
    for s, e, _, _, key in sorted(entries, reverse=True):
        masked = masked[:s] + mapping[key] + masked[e:]
    table = [[ph, key.rsplit(" (", 1)[0], key.rsplit(" (", 1)[1][:-1], notes.get(key, "")]
             for key, ph in sorted(mapping.items(), key=lambda kv: kv[1])]
    return masked, table


def restore_values(table):
    """가명 → 복원할 값. 여러 값이 한 가명을 쓰면(김서진·서진) 가장 긴 값(성 있는 이름)으로."""
    best = {}
    for row in table:
        ph, value = row[0], row[1]
        if ph not in best or len(value) > len(best[ph]):
            best[ph] = value
    return best


PARTICLES = [("으로", "로"), ("이랑", "랑"), ("은", "는"), ("이", "가"), ("을", "를"), ("과", "와"), ("아", "야")]


def fix_particle(value, rest):
    """복원한 값의 받침에 맞게 바로 뒤 조사를 고친다: '[이름_1]은' → '예서는'"""
    b = has_batchim(value[-1]) if value else False
    for with_b, without_b in PARTICLES:
        for cand in (with_b, without_b):
            if rest.startswith(cand) and (len(rest) == len(cand) or not ("가" <= rest[len(cand)] <= "힣")):
                if with_b == "으로" and value[-1:] and (ord(value[-1]) - 0xAC00) % 28 == 8:
                    right = "로"                      # ㄹ 받침 뒤에는 '로'
                else:
                    right = with_b if b else without_b
                return right + rest[len(cand):]
    return rest


def restore(answer, table):
    """AI 답변 속 가명을 원래 값으로. AI가 '이름_1', '[이름 1]'처럼 모양을 바꿔도 찾는다."""
    if not table:
        return answer, "가명 처리를 먼저 해 주세요."
    restored, found = answer, []
    for ph, value in sorted(restore_values(table).items(), key=lambda kv: -len(kv[0])):
        if not re.fullmatch(r"\[[가-힣]+_\d+\]", ph):
            continue
        typ, num = ph[1:-1].rsplit("_", 1)
        rx = re.compile(rf"(?:\[\s*)?{typ}\s*[_\- ]?\s*{num}(?!\d)(?:\s*\])?")
        pieces, pos, n = [], 0, 0
        for m in rx.finditer(restored):
            pieces.append(restored[pos:m.start()])
            pieces.append(value)
            pos = m.end()
            n += 1
        if n:
            rest = restored[pos:]
            # 조사 고치기: 각 치환 위치 뒤를 다시 조립
            rebuilt = ""
            for i in range(0, len(pieces), 2):
                seg = pieces[i]
                if i > 0:
                    seg = fix_particle(pieces[i - 1], seg)
                rebuilt += seg + (pieces[i + 1] if i + 1 < len(pieces) else "")
            restored = rebuilt + fix_particle(value, rest)
            found.append(ph)
    left = re.findall(r"\[(?:이름|기관|장소|날짜|전화번호|이메일|학번)_\d+\]", restored)
    msg = f"복원한 가명 {len(found)}종"
    if left:
        msg += f" · ⚠️ 복원하지 못한 표시: {', '.join(sorted(set(left)))}"
    return restored, msg


# ---------------------------------------------------------------
# 화면
# ---------------------------------------------------------------
def build(model_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForTokenClassification.from_pretrained(model_dir).to(device).eval()

    def run_detect(text, types, allow_text):
        allow = [w.strip() for w in (allow_text or "").split(",") if w.strip()]
        t0 = time.perf_counter()
        sure, unsure = [], []
        for m in re.finditer(r"[^\n]+", text):          # 문단(줄) 단위로 나눠서 처리
            s1, s2 = detect_with_unsure(tok, mdl, m.group(), device, allow=allow)
            sure += [[m.start() + s, m.start() + e, t] for s, e, t in s1]
            unsure += [[m.start() + s, m.start() + e, t] for s, e, t in s2]
        ms = (time.perf_counter() - t0) * 1000

        marks = [(s, e, KOR[t]) for s, e, t in sure] + [(s, e, "확인 필요") for s, e, t in unsure]
        highlighted, pos = [], 0
        for s, e, lab in sorted(marks):
            if s < pos:
                continue
            if s > pos:
                highlighted.append((text[pos:s], None))
            highlighted.append((text[s:e], lab))
            pos = e
        highlighted.append((text[pos:], None))

        keys = list(dict.fromkeys(f"{text[s:e]} ({KOR[t]})" for s, e, t in sorted(sure)))
        ukeys = [k for k in dict.fromkeys(f"{text[s:e]} ({KOR[t]})" for s, e, t in sorted(unsure)) if k not in keys]
        choices = [(k, k) for k in keys] + [(f"⚠️ {k} · 확인 필요", k) for k in ukeys]
        default = [k for k in keys if k.rsplit(" (", 1)[1][:-1] in types]
        info = f"찾은 개인정보 {len(keys)}개"
        if ukeys:
            info += f" · 애매한 후보 {len(ukeys)}개(노란색, 기본 해제 — 개인정보면 체크)"
        info += f" · 처리 시간 {ms:.0f}ms ({device.upper()})"
        return highlighted, gr.CheckboxGroup(choices=choices, value=default), sure + [u + ["?"] for u in unsure], info

    def risk_message(text, spans, chosen):
        """재식별 위험 경고: 가리지 않고 남겨 둔 정보를 보고 판단"""
        chosen = set(chosen or [])
        left, unsure_left = set(), 0
        for sp in (spans or []):
            s, e, t = sp[:3]
            if f"{text[s:e]} ({KOR[t]})" in chosen:
                continue
            if len(sp) > 3:
                unsure_left += 1          # 애매한 후보는 따로 안내
            else:
                left.add(KOR[t])
        direct_left = sorted(left & set(DIRECT))
        indirect_left = sorted(left & set(INDIRECT))
        msgs = []
        if direct_left:
            msgs.append(f"⚠️ **직접 식별자({', '.join(direct_left)})**가 가려지지 않았어요. 이 정보 하나만으로 누군지 알 수 있어요.")
        if len(indirect_left) >= 2:
            msgs.append(f"⚠️ **간접 식별자 {len(indirect_left)}종({', '.join(indirect_left)})**이 함께 남아 있어요. "
                        "하나씩은 약해도 모이면 누군지 특정될 수 있어요.")
        if unsure_left:
            msgs.append(f"🟡 애매한 후보 {unsure_left}개를 가리지 않았어요. 개인정보라면 체크한 뒤 다시 가명 처리하세요.")
        if not (direct_left or len(indirect_left) >= 2):
            msgs.insert(0, "✅ 남아 있는 식별 정보 조합의 위험이 낮아요.")
        return "\n\n".join(msgs)

    def run_mask(text, spans, chosen, add_instr):
        masked, table = pseudonymize(text, spans or [], set(chosen or []))
        if add_instr:
            masked = INSTRUCTION + masked
        return masked, table, table, risk_message(text, spans, chosen)

    def run_remask(text, spans, chosen, edited):
        """사용자가 대응표의 '가명' 칸을 고치면(같은 사람 묶기·나누기) 그대로 다시 적용"""
        rows = edited.values.tolist() if hasattr(edited, "values") else (edited or [])
        override = {f"{r[1]} ({r[2]})": str(r[0]) for r in rows if r and r[0]}
        masked, table = pseudonymize(text, spans or [], set(chosen or []), override)
        return INSTRUCTION + masked, table, table

    import inspect
    bkw = {"title": "개인정보 보호 첨삭 도우미"}
    if "css" in inspect.signature(gr.Blocks).parameters:      # 예전 Gradio는 여기서 디자인을 받음
        bkw.update(css=CSS, theme=make_theme())
    with gr.Blocks(**bkw) as demo:
        gr.HTML("<div id='hero'><h1>학생 문서 속 <mark>개인정보</mark>를 찾아 가립니다</h1>"
                "<p>생성형 AI에 글을 맡기기 전에 개인정보를 가명으로 바꾸고, 받은 답변을 원래대로 되돌립니다. "
                "모든 처리는 이 컴퓨터 안에서만 이루어집니다.</p></div>")
        spans_state = gr.State([])
        table_state = gr.State([])

        with gr.Row():
            with gr.Column():
                gr.Markdown("### ① 문서 붙여넣기", elem_classes="step")
                src = gr.Textbox(label="첨삭받을 글", lines=8, value=EXAMPLE)
                types = gr.CheckboxGroup(DIRECT + INDIRECT, value=DIRECT + INDIRECT,
                                         label="기본으로 가릴 종류 (지원 회사명처럼 첨삭에 필요한 건 빼도 돼요)")
                allow_box = gr.Textbox(label="절대 가리지 않을 단어 (쉼표로 구분 · Python, Git 같은 기술 이름은 기본 포함)",
                                       placeholder="예: 멋쟁이사자처럼, 캡스톤디자인")
                btn_detect = gr.Button("개인정보 찾기", variant="primary")
            with gr.Column():
                gr.Markdown("### ② 찾은 결과 확인", elem_classes="step")
                hl = gr.HighlightedText(label="찾은 개인정보", combine_adjacent=False, color_map=COLOR_MAP)
                info = gr.Markdown()
                chosen = gr.CheckboxGroup(label="가릴 항목 (체크 해제하면 그대로 둠 · 놓친 게 없는지 꼭 확인)")
                add_instr = gr.Checkbox(value=True, label="AI에게 '가명 표시는 그대로 두라'는 요청문 함께 붙이기")
                btn_mask = gr.Button("가명 처리", variant="primary")
                risk = gr.Markdown()

        gr.Markdown("### ③ 가명 처리된 글 → 복사해서 AI에 붙여넣기", elem_classes="step")
        with gr.Row():
            masked = gr.Textbox(label="AI에 보낼 글 (개인정보 없음)", lines=6)
            with gr.Column():
                table_view = gr.Dataframe(headers=["가명", "원래 값", "종류", "메모"],
                                          label="대응표 (이 컴퓨터에만 있음 · '가명' 칸을 고쳐 같은 사람을 묶거나 나눌 수 있어요)",
                                          interactive=True)
                btn_remask = gr.Button("대응표 수정 반영")

        gr.Markdown("### ④ AI 답변 붙여넣기 → 복원", elem_classes="step")
        answer = gr.Textbox(label="AI가 첨삭한 답변", lines=6,
                            placeholder="AI에게 '[이름_1] 같은 표시는 그대로 두고 첨삭해 줘'라고 함께 요청하면 좋아요.")
        btn_restore = gr.Button("복원", variant="primary")
        restored = gr.Textbox(label="복원된 최종 글", lines=6)
        restore_msg = gr.Markdown()

        btn_detect.click(run_detect, [src, types, allow_box], [hl, chosen, spans_state, info])
        btn_mask.click(run_mask, [src, spans_state, chosen, add_instr], [masked, table_view, table_state, risk])
        btn_remask.click(run_remask, [src, spans_state, chosen, table_view], [masked, table_view, table_state])
        btn_restore.click(restore, [answer, table_state], [restored, restore_msg])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/stage2_roberta_v2/best")
    args = ap.parse_args()
    launch(build(args.model))   # 외부 공개 안 함(share=False 기본값): 이 컴퓨터에서만 접속
