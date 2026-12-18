"""
2단계용 '학생 문서' 합성 데이터 만들기 (GPU 필요 없음)

원리: 빈칸 문장 틀 + 가짜 값 → 빈칸에 무엇을 넣었는지 알기 때문에 정답(위치·종류)이 자동으로 생긴다.
- 문장 틀 그룹 A → 학습용(train_A.jsonl), 학습 중 확인용(dev_A.jsonl)
- 문장 틀 그룹 B → 평가① 새 유형(eval_B.jsonl)  ※ 이름 목록도 A/B를 나눠서, 처음 보는 이름도 찾는지 확인
- 모든 값은 가짜. 실제 개인정보는 쓰지 않는다.

실행: python make_student_data.py            (기본: 학습 5,000 / 확인 500 / 평가 1,000문장)
결과: data/ 폴더에 jsonl 파일 + 화면에 예시 출력
"""
import argparse
import json
import os
import random
import re

# ---------------------------------------------------------------
# 1. 가짜 값 목록
# ---------------------------------------------------------------
SURNAMES = ["김", "이", "박", "최", "정", "강", "조", "윤", "장", "임", "한", "오", "서", "신", "권",
            "황", "안", "송", "류", "홍", "전", "고", "문", "양", "손", "배", "백", "허", "남", "심"]

# 이름 목록은 A(학습용)와 B(평가용)를 겹치지 않게 나눈다.
# '하늘·보람·슬기·한결'처럼 일반 단어와 같은 이름도 일부러 넣는다.
GIVEN_A = ["다영", "민준", "서연", "지호", "하은", "도윤", "수빈", "예준", "지민", "서준", "하늘", "보람",
           "유진", "현우", "채원", "시우", "지우", "은우", "소율", "건우", "나연", "태윤", "가은", "주원",
           "다은", "승민", "예린", "준혁", "아린", "민서", "한결", "다솜", "윤서", "재희", "세아", "하준"]
TECHS = ["Python", "PyTorch", "TensorFlow", "pandas", "NumPy", "Git", "GitHub", "Linux", "Docker", "SQL",
         "Java", "C++", "React", "Spring", "Hugging Face", "OpenCV", "AWS", "Notion", "Figma", "FastAPI"]
K12 = ["한빛초", "새솔초", "가람초등학교", "푸른중", "새솔중학교", "한빛고", "은하고등학교", "별빛초"]
GIVEN_B = ["슬기", "나래", "가람", "은솔", "지환", "서윤", "우진", "하린", "도현", "수아", "민재", "예서",
           "태민", "소희", "규리", "선우", "채윤", "단비"]

SCHOOLS = ["한남대", "한남대학교", "충남대", "충남대학교", "한밭대", "카이스트", "서울대", "연세대",
           "고려대", "부산대", "전남대", "경북대", "대전고", "한빛고등학교", "새솔중학교", "목원대", "배재대"]
COMPANIES = ["삼성전자", "네이버", "카카오", "LG화학", "현대자동차", "SK하이닉스", "토스", "쿠팡",
             "한국전력공사", "대전시청", "한화에어로스페이스", "당근마켓", "CJ제일제당", "KT"]
DEPTS = ["AI융합학과", "컴퓨터공학과", "경영학과", "산업디자인학과", "전자공학과", "국어국문학과"]
PLACES = ["대전", "서울", "부산", "세종", "청주", "유성구", "대덕구", "둔산동", "오정동", "강남역",
          "대전역", "엑스포시민광장", "경복궁", "제주도", "해운대", "한빛탑", "갑천", "성수동"]
CITIES = ["대전광역시", "서울특별시", "세종특별자치시", "충청남도 천안시", "부산광역시"]
GUS = ["유성구", "대덕구", "서구", "중구", "동구", "마포구", "강남구"]
ROADS = ["대학로", "한빛로", "새솔길", "푸른마을로", "중앙로", "은하수로", "별빛길"]
EMAIL_DOMAINS = ["gmail.com", "naver.com", "daum.net", "example.com", "school.ac.kr"]
WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]


def fake_given(group):
    return random.choice(GIVEN_A if group == "A" else GIVEN_B)


def fake_date():
    y, m, d = random.randint(2023, 2027), random.randint(1, 12), random.randint(1, 28)
    return random.choice([
        f"{y}년 {m}월 {d}일", f"{m}월 {d}일", f"{y}년 {m}월", f"{y}.{m:02d}.{d:02d}",
        f"{y}년 {m}월 {d}일({random.choice(WEEKDAYS)})", f"{m}월 {d}일 {random.choice(WEEKDAYS)}요일",
    ])


def fake_phone():
    a, b = random.randint(1000, 9999), random.randint(1000, 9999)
    return random.choice([f"010-{a}-{b}", f"010 {a} {b}", f"010{a}{b}",
                          f"042-{random.randint(200, 999)}-{b}"])


def fake_email():
    letters = "abcdefghijklmnopqrstuvwxyz"
    uid = "".join(random.choice(letters) for _ in range(random.randint(4, 8)))
    if random.random() < 0.5:
        uid += str(random.randint(1, 99))
    return f"{uid}@{random.choice(EMAIL_DOMAINS)}"


def fake_sid_v1():
    """평가용(그룹 B) 학번 — 비교를 위해 처음 만든 방식(8자리) 그대로 유지"""
    return f"20{random.randint(18, 26)}{random.randint(0, 9999):04d}"


def fake_sid():
    """대학 학번: 학교마다 8·9·10자리로 다름"""
    n = random.choice([4, 4, 5, 6])
    return f"20{random.randint(18, 26)}{random.randint(0, 10 ** n - 1):0{n}d}"


def fake_classno():
    """초·중·고 학번: '6학년 5반 31번' 형식"""
    return random.choice(["{g}학년 {c}반 {n}번", "{g}학년{c}반{n}번", "{g}학년 {c}반 {n}번"]).format(
        g=random.randint(1, 6), c=random.randint(1, 12), n=random.randint(1, 35))


def fake_addr():
    return f"{random.choice(CITIES)} {random.choice(GUS)} {random.choice(ROADS)} {random.randint(1, 200)}"


# ---------------------------------------------------------------
# 2. 한국어 조사 맞추기 (받침에 따라 은/는, 이/가 …)
# ---------------------------------------------------------------
DIGIT_FINAL = {"0": "ㅇ", "1": "ㄹ", "2": "", "3": "ㅁ", "4": "", "5": "", "6": "ㄱ", "7": "ㄹ", "8": "ㄹ", "9": ""}
LATIN_FINAL = {"m": "ㅁ", "n": "ㄴ", "b": "ㅂ", "p": "ㅂ", "k": "ㄱ", "t": "ㅅ", "g": "ㄱ", "l": "ㄹ", "r": "ㄹ"}


def final_sound(word):
    """마지막 글자의 받침: ''(없음), 'ㄹ', 또는 그 외 받침"""
    ch = word[-1]
    if "가" <= ch <= "힣":
        jong = (ord(ch) - 0xAC00) % 28
        return "" if jong == 0 else ("ㄹ" if jong == 8 else "o")
    if ch.isdigit():
        f = DIGIT_FINAL[ch]
        return "" if f == "" else ("ㄹ" if f == "ㄹ" else "o")
    f = LATIN_FINAL.get(ch.lower(), "")
    return "" if f == "" else ("ㄹ" if f == "ㄹ" else "o")


def josa(word, kind):
    f = final_sound(word)
    has = f != ""
    table = {"은": ("은", "는"), "이": ("이", "가"), "을": ("을", "를"), "와": ("과", "와"),
             "아": ("아", "야"), "이라": ("이라", "라")}
    if kind == "로":
        return "로" if (not has or f == "ㄹ") else "으로"
    a, b = table[kind]
    return a if has else b


# ---------------------------------------------------------------
# 3. 문장 틀
#   {슬롯}       : 가짜 값이 들어가는 자리 → 자동으로 정답 생성
#   {슬롯}{은}   : 앞 값의 받침에 맞는 조사 (은/는, 이/가, 을/를, 와/과, 아/야, 로/으로, 이라/라)
#   [글자|종류]  : 문장 틀에 고정된 개체 (예: [서울대공원|LOC])
#   NAME=성+이름, GIVEN=이름만, CASUAL=다영이처럼 부르는 말(정답은 '다영'까지만)
# ---------------------------------------------------------------
TEMPLATES_A = [
    # 자소서
    "저는 {SCHOOL}에서 인공지능을 공부하고 있는 {NAME}입니다.",
    "{SCHOOL} {DEPT}에 재학 중인 {NAME}{은} 데이터 분석 직무에 지원합니다.",
    "{DATE}부터 {COMPANY}에서 인턴으로 근무하며 정말 많은 것을 배웠습니다.",
    "{PLACE}에서 열린 해커톤에 참가해 {GIVEN}{와} 함께 대상을 받았습니다.",
    "지원자 연락처: {PHONE} / 이메일: {EMAIL}",
    "학번 {SID}, {SCHOOL} {DEPT} 3학년 {NAME}입니다.",
    "팀장이었던 {NAME} 선배의 조언 덕분에 한결 수월하게 프로젝트를 마무리할 수 있었습니다.",
    "{COMPANY}의 인재상인 도전과 협력은 제가 {SCHOOL}에서 쌓아 온 경험과 맞닿아 있습니다.",
    "봉사활동을 하며 보람을 느꼈고, {DATE}에는 {PLACE}에서 아이들에게 코딩을 가르쳤습니다.",
    "{NAME} 교수님 연구실에서 학부연구생으로 활동했습니다.",
    "어려운 상황에서도 슬기롭게 문제를 해결하는 것이 저의 강점이며, 이를 {COMPANY}에서 발휘하고 싶습니다.",
    "고향인 {PLACE}{을} 떠나 {SCHOOL}에 진학한 뒤 정말 다양한 사람들을 만났습니다.",
    # 동아리 보고서
    "{DATE} 정기 행사에 {NAME} 외 15명이 참여했습니다.",
    "행사 장소: {PLACE} / 담당자: {NAME} ({PHONE})",
    "{DATE} {PLACE}에서 진행된 봉사활동에는 {GIVEN}{와} {GIVEN2}{이} 참석했다.",
    "후원 기관인 {COMPANY}의 지원으로 행사를 무사히 마쳤습니다.",
    "문의 사항은 총무 {NAME}({EMAIL})에게 연락 바랍니다.",
    "{SCHOOL} 학생회와 공동으로 {DATE}에 축제를 개최했다.",
    "이번 학기 신입 부원은 {NAME}, {NAME2}, {NAME3} 세 명입니다.",
    "하늘이 맑아 야외 행사를 {PLACE}에서 예정대로 진행했다.",
    "참가비 정산은 {DATE}까지 완료하며, 문의는 {PHONE}{로} 하면 된다.",
    "{NAME} 회장은 정리된 결과를 {DATE} 총회에서 발표할 예정이다.",
    "[서울대공원|LOC]으로 현장학습을 다녀온 뒤 {NAME}{이} 소감문을 작성했다.",
    "이번 프로젝트는 팀원 모두에게 보람이 컸고 정말 값진 경험이었다.",
    # 팀플 회의록
    "참석자: {NAME}, {NAME2}, {NAME3} / 일시: {DATE}",
    "{CASUAL}{이} {DATE}까지 자료 조사를 맡기로 했다.",
    "다음 회의는 {DATE} {PLACE} 스터디룸에서 진행한다.",
    "{NAME} 학생은 발표 자료를, {NAME2} 학생은 보고서 초안을 담당한다.",
    "{GIVEN}{아}, 오늘 회의록 정리 부탁해!",
    "자료는 {EMAIL}{로} 보내 주세요.",
    "{SCHOOL} 공모전 제출 마감은 {DATE}이다.",
    "{NAME}{이} 정말 꼼꼼하게 회의 내용을 정리해 주었다.",
    "학번 {SID}인 {NAME} 학생의 출석이 확인되지 않았다.",
    "{COMPANY} 현직자 멘토링은 {DATE} 오후에 {PLACE}에서 열린다.",
    "{CASUAL}{은} 회의 내내 정말 적극적이었다.",
    "주소는 {ADDR}이며, 우편물은 {NAME} 앞으로 보내면 된다.",
    "{CASUAL}{은} {SCHOOL} 동아리 회장이다.",
    "{DATE} 기준 {NAME}의 연락처가 {PHONE}{로} 변경되었습니다.",
    "[서울대|ORG]에 재학 중인 {NAME}{은} 주말마다 [서울대공원|LOC]에서 봉사를 한다.",
    "정확한 일정은 {DATE}에 공지하겠습니다.",
    "인증번호 {RANDNUM}{을} 입력해 주세요.",
    "강의실 302호에서 {NAME} 조교님과 면담했다.",
    # 학번이 '학번'이라는 단어 없이 나오는 문장 (v2 추가: 단어가 아니라 문맥을 배우도록)
    "{NAME}({SID}) 학생의 과제가 아직 제출되지 않았습니다.",
    "{SID} {NAME} 출석, {SID2} {NAME2} 지각",
    "학적번호 {SID}{로} 수강 신청 내역을 확인했다.",
    "제출 파일 이름은 '{SID}_{NAME}_보고서'로 통일해 주세요.",
    "장학금 신청서에 {SCHOOL} 학생 번호 {SID}{을} 적어 냈다.",
    "조원 명단: {NAME}·{SID}, {NAME2}·{SID2}",
    # 숫자지만 개인정보가 아닌 문장 (헷갈리는 반례)
    # 기술 스택 (v3 추가) — 도구 이름은 개인정보 아님
    "사용 가능한 기술 스택은 {TECH}, {TECH2}, {TECH3}입니다.",
    "{TECH}{로} 데이터를 전처리하고 {TECH2}{로} 모델을 학습했으며, 코드는 {TECH3}에 정리했습니다.",
    "{COMPANY} 인턴 기간 동안 {NAME} 멘토님께 {TECH} 활용법을 배웠습니다.",
    # 초·중·고 학번(학년·반·번호) (v3 추가) — '3학년'만 있는 건 개인정보 아님
    "{K12} {CLASSNO} {NAME}입니다.",
    "교육봉사 때 만난 {K12} {CLASSNO} {GIVEN}{은} 수학을 가장 좋아했다.",
    "멘토링 대상: {K12} {CLASSNO} {NAME} (보호자 연락처 {PHONE})",
    "저는 {SCHOOL} {DEPT} 3학년으로, 2학년 때부터 동아리 회장을 맡았습니다.",
    "주문번호 {RANDNUM}의 배송이 시작되었습니다.",
    "{DATE} 기준 동아리 예산 잔액은 {RANDNUM}원이다.",
]

TEMPLATES_B = [
    "안녕하세요, 저는 {SCHOOL} 2학년 {NAME}{이라}고 합니다.",
    "{COMPANY} 서류 합격 소식을 {DATE}에 들었을 때 정말 기뻤습니다.",
    "{CASUAL}{와} 나는 {PLACE} 근처 카페에서 밤새 과제를 했다.",
    "회의 일시 {DATE}, 장소 {PLACE}, 기록 {NAME}",
    "궁금한 점은 {NAME} 간사님({PHONE}, {EMAIL})께 문의해 주세요.",
    "{SCHOOL}{을} 졸업한 {NAME} 선배가 {COMPANY}에 입사했다.",
    "학생증 번호 {SID}{로} 도서관 출입 기록을 조회했다.",
    "하늘이 유난히 높던 {DATE}, 우리는 {PLACE}{로} 답사를 떠났다.",
    "{GIVEN} 씨가 작성한 초안을 {NAME2} 씨가 검토하기로 했다.",
    "현재 거주지는 {ADDR}이고, 비상 연락처는 {PHONE}입니다.",
    "슬기로운 동아리 생활을 위해 {NAME} 회장님이 {DATE}에 MT를 계획했다.",
    "{COMPANY} 채용 설명회는 [서울대공원|LOC] 근처 컨벤션센터에서 열렸다.",
    "{GIVEN}{아}, {DATE} 발표 자료 꼭 챙겨 와!",
    "정말 고생 많았어요. 다음 모임은 {PLACE}에서 해요.",
]

SLOT_TYPE = {"NAME": "NAME", "NAME2": "NAME", "NAME3": "NAME", "GIVEN": "NAME", "GIVEN2": "NAME",
             "CASUAL": "NAME", "SCHOOL": "ORG", "K12": "ORG", "COMPANY": "ORG", "CLASSNO": "SID", "PLACE": "LOC", "ADDR": "LOC",
             "DATE": "DATE", "PHONE": "PHONE", "EMAIL": "EMAIL", "SID": "SID", "SID2": "SID",
             "DEPT": None, "RANDNUM": None, "TECH": None, "TECH2": None, "TECH3": None}   # None = 개인정보 아님(O)

TOKEN_RE = re.compile(r"\{(\w+)\}|\[([^|\]]+)\|(\w+)\]")
JOSA_KINDS = {"은", "이", "을", "와", "아", "로", "이라"}


def fill(template, group):
    """문장 틀 하나를 채워 (문장, 정답 위치 목록) 을 돌려준다."""
    text, spans, last_word = "", [], ""
    pos = 0
    for m in TOKEN_RE.finditer(template):
        text += template[pos:m.start()]
        last_word = text.rstrip()[-1:] or last_word
        if m.group(1):
            key = m.group(1)
            if key in JOSA_KINDS:                       # 조사
                text += josa(last_word, key)
            else:                                       # 빈칸
                value, ent_len = make_value(key, group)
                start = len(text)
                text += value
                etype = SLOT_TYPE[key]
                if etype:
                    spans.append([start, start + ent_len, etype])
                last_word = value
        else:                                           # [고정 개체|종류]
            surface, etype = m.group(2), m.group(3)
            spans.append([len(text), len(text) + len(surface), etype])
            text += surface
            last_word = surface
        pos = m.end()
    text += template[pos:]
    return text, spans


def make_value(key, group):
    """(넣을 글자, 정답으로 칠 글자 수)"""
    if key in ("NAME", "NAME2", "NAME3"):
        v = random.choice(SURNAMES) + fake_given(group)
        return v, len(v)
    if key in ("GIVEN", "GIVEN2"):
        v = fake_given(group)
        return v, len(v)
    if key == "CASUAL":                                  # 다영이 / 하루
        g = fake_given(group)
        v = g + ("이" if final_sound(g) else "")
        return v, len(g)                                 # 정답은 이름 부분만
    if key in ("SID", "SID2") and group == "B":
        v = fake_sid_v1()
        return v, len(v)
    gen = {"SCHOOL": lambda: random.choice(SCHOOLS), "COMPANY": lambda: random.choice(COMPANIES),
           "PLACE": lambda: random.choice(PLACES), "ADDR": fake_addr, "DATE": fake_date,
           "PHONE": fake_phone, "EMAIL": fake_email, "SID": fake_sid, "SID2": fake_sid, "CLASSNO": fake_classno, "TECH": lambda: random.choice(TECHS), "TECH2": lambda: random.choice(TECHS),
           "TECH3": lambda: random.choice(TECHS), "K12": lambda: random.choice(K12), "DEPT": lambda: random.choice(DEPTS),
           "RANDNUM": lambda: str(random.randint(10000000, 99999999))}
    v = gen[key]()
    return v, len(v)


def generate(templates, group, n, seed):
    random.seed(seed)
    out = []
    for i in range(n):
        tid = i % len(templates)                         # 모든 틀이 고르게 쓰이도록
        text, spans = fill(templates[tid], group)
        out.append({"text": text, "spans": spans, "group": group, "template_id": f"{group}{tid:02d}"})
    random.shuffle(out)
    return out


def save(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def show(row):
    t, marks = row["text"], sorted(row["spans"], key=lambda s: -s[0])
    for s, e, ty in marks:
        t = t[:s] + f"[{t[s:e]}/{ty}]" + t[e:]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=5000)
    ap.add_argument("--n_dev", type=int, default=500)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train = generate(TEMPLATES_A, "A", args.n_train, seed=1)
    dev = generate(TEMPLATES_A, "A", args.n_dev, seed=2)
    evalb = generate(TEMPLATES_B, "B", args.n_eval, seed=3)
    save(train, f"{args.out}/train_A.jsonl")
    save(dev, f"{args.out}/dev_A.jsonl")
    save(evalb, f"{args.out}/eval_B.jsonl")

    print(f"문장 틀: 그룹 A {len(TEMPLATES_A)}개, 그룹 B {len(TEMPLATES_B)}개")
    print(f"저장: train_A {len(train)} / dev_A {len(dev)} / eval_B {len(evalb)} 문장 → {args.out}/")
    print("\n[학습용 예시]")
    for r in train[:8]:
        print(" ", show(r))
    print("\n[평가용(새 유형) 예시]")
    for r in evalb[:5]:
        print(" ", show(r))


if __name__ == "__main__":
    main()
