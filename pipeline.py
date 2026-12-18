"""
개인정보 탐지 파이프라인 (평가 코드와 데모가 함께 쓰는 핵심 모듈)

  모델 예측  →  후처리 규칙(하이브리드)  →  개인정보 위치 목록 [시작, 끝, 종류]

후처리 규칙
  ① 형식 맞추기: 전화번호·이메일·학번은 모델이 '이 근처에 그 정보가 있다'고 판단하면,
     정규식으로 찾은 전체 형식(010-1234-5678, abc@naver.com, 20231234)으로 범위를 넓힌다.
     형식이 확실하면(@가 있으면 이메일, 010으로 시작하는 11자리면 전화번호) 종류도 바로잡는다.
     → 종류 판단은 모델(문맥), 범위는 규칙(형식)
  ② 조사 떼기: '서윤아', '예서야', '다영이'처럼 이름에 붙은 부르는 말을 떼어 낸다.
     받침 규칙을 써서 '김세아'처럼 원래 이름이 '아'로 끝나는 경우는 건드리지 않는다.

정규식 기준선(비교용)도 여기 있다: regex_baseline(text, use_name_dict=...)
"""
import re

# ---------------------------------------------------------------
# 형식 정규식
# ---------------------------------------------------------------
PHONE_RE = re.compile(r"(?<!\d)(?:01[016789]|0\d{1,2})[-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SID_RE = re.compile(r"(?<!\d)20\d{6,8}(?!\d)")        # 20으로 시작하는 8~10자리 숫자 (대학 학번)
CLASS_RE = re.compile(r"\d{1,2}\s?학년\s?\d{1,2}\s?반\s?\d{1,2}\s?번")  # 초·중·고 '6학년 5반 31번' (학년만 있으면 해당 없음)
FORMAT_RES = {"PHONE": PHONE_RE, "EMAIL": EMAIL_RE, "SID": SID_RE}
# 고유식별정보(규칙만으로 찾음: 형식이 확실해서 학습 없이도 정확)
RRN_RE = re.compile(r"(?<!\d)(\d{6})\s?-\s?([1-8]\d{6})(?!\d)")                 # 주민등록번호·외국인등록번호
ACCOUNT_RE = re.compile(r"(?<![\d-])\d{2,6}-\d{2,6}-\d{2,8}(?:-\d{1,3})?(?![\d-])")  # 계좌번호 모양
ACCOUNT_CUE = re.compile(r"계좌|은행|입금|송금|이체|뱅크|농협|국민|신한|우리|하나|기업|카카오뱅크|토스")


def rrn_valid(front, back):
    """주민등록번호 검증: 생년월일 형식 + (2020년 10월 이전 발급분은) 체크섬. 체크섬이 안 맞아도 형식이 맞으면 가린다."""
    mm, dd = int(front[2:4]), int(front[4:6])
    return 1 <= mm <= 12 and 1 <= dd <= 31


def add_id_numbers(text, spans):
    """규칙 ⑤: 주민등록번호, 계좌번호(앞뒤 30자 안에 '계좌·은행·입금' 같은 단서가 있을 때만)"""
    out = list(spans)
    found = []
    for m in RRN_RE.finditer(text):
        if rrn_valid(m.group(1), m.group(2)):
            found.append([m.start(), m.end(), "RRN"])
    for m in ACCOUNT_RE.finditer(text):
        if PHONE_RE.fullmatch(m.group()):
            continue
        if ACCOUNT_CUE.search(text[max(0, m.start() - 30):m.end() + 30]):
            found.append([m.start(), m.end(), "ACCOUNT"])
    for f in found:
        out = [x for x in out if not (x[0] < f[1] and f[0] < x[1])]
        out.append(f)
    return sorted(out)


def has_batchim(ch):
    if "가" <= ch <= "힣":
        return (ord(ch) - 0xAC00) % 28 != 0
    return False


# ---------------------------------------------------------------
# 1. 모델 예측 → 글자 위치
# ---------------------------------------------------------------
def token_probs(tok, mdl, text, device="cpu", max_length=256):
    """토큰마다 15개 라벨 확률(softmax)"""
    import torch
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=max_length)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        probs = mdl(**enc).logits.softmax(-1)[0].cpu().tolist()
    return offsets, probs


def labels_at(probs, id2label, threshold=None):
    """threshold=None: 가장 높은 라벨(기본).  threshold=t: '개인정보일 확률(1-P(O))'이 t 이상이면 개인정보로 판단.
    t를 낮출수록 더 많이 찾고(재현율↑) 잘못 찾는 것도 늘어난다(정밀도↓)."""
    o_id = [i for i, l in id2label.items() if l == "O"][0]
    out = []
    for p in probs:
        if threshold is None:
            out.append(id2label[max(range(len(p)), key=p.__getitem__)])
        else:
            best = max((i for i in range(len(p)) if i != o_id), key=p.__getitem__)
            out.append(id2label[best] if 1 - p[o_id] >= threshold else "O")
    return out


def predict_spans(tok, mdl, text, device="cpu", max_length=256, threshold=None):
    offsets, probs = token_probs(tok, mdl, text, device, max_length)
    id2label = {int(k): v for k, v in mdl.config.id2label.items()}
    return decode(text, offsets, labels_at(probs, id2label, threshold))


def decode(text, offsets, labels):
    """토큰별 B/I/O → [시작, 끝, 종류] 목록"""
    spans, cur = [], None
    for (s, e), lab in zip(offsets, labels):
        if s == e:
            continue
        while s < e and text[s] == " ":
            s += 1
        if lab == "O" or s >= e:
            if cur:
                spans.append(cur)
                cur = None
            continue
        bio, typ = lab.split("-", 1)
        if bio == "B" or cur is None or cur[2] != typ:
            if cur:
                spans.append(cur)
            cur = [s, e, typ]
        else:
            cur[1] = e
    if cur:
        spans.append(cur)
    return spans


# ---------------------------------------------------------------
# 2. 후처리 규칙
# ---------------------------------------------------------------
def snap_formats(text, spans):
    """규칙 ①: 전화번호·이메일·학번 범위를 형식 전체로 넓히고, 형식이 확실하면 종류를 바로잡는다."""
    matches = []
    for typ, rx in FORMAT_RES.items():
        for m in rx.finditer(text):
            matches.append((m.start(), m.end(), typ))
    # 겹치는 형식이 있으면 더 긴 것(예: 이메일 안의 숫자보다 이메일 전체)을 우선
    matches.sort(key=lambda x: -(x[1] - x[0]))

    out, used = [], set()
    for s, e, typ in spans:
        hit = None
        if typ in FORMAT_RES or any(ch.isdigit() or ch == "@" for ch in text[s:e]):
            for ms, me, mtyp in matches:
                if ms < e and s < me:
                    hit = (ms, me, mtyp)
                    break
        if hit:
            ms, me, mtyp = hit
            if (ms, me) in used:
                continue                       # 같은 형식을 이미 하나로 합쳤음
            used.add((ms, me))
            # 종류: 이메일/전화번호는 형식이 곧 종류. 학번 형식(8자리)은 모델이 개인정보로 본 경우만 학번
            new_typ = mtyp if mtyp in ("EMAIL", "PHONE") else (typ if typ in FORMAT_RES else "SID")
            out.append([ms, me, new_typ])
        else:
            out.append([s, e, typ])
    return merge_same(out)


VOCATIVE = {"아": True, "야": False}          # 아: 앞 글자에 받침 있을 때 / 야: 없을 때
CASUAL_I = "이"                                # 다영이(가/는) : 받침 있는 이름 뒤


def strip_name_particles(text, spans):
    """규칙 ②: 이름 끝에 붙은 부르는 말(아/야/이)을 문법에 맞을 때만 떼어 낸다."""
    out = []
    for s, e, typ in spans:
        if typ == "NAME" and e - s >= 3 and e <= len(text):
            last, prev = text[e - 1], text[e - 2]
            if last in VOCATIVE and has_batchim(prev) == VOCATIVE[last]:
                e -= 1
            elif last == CASUAL_I and has_batchim(prev):
                e -= 1
        out.append([s, e, typ])
    return out


def merge_same(spans):
    """완전히 같은 위치·종류 중복 제거 + 바로 붙어 있는 같은 종류 합치기"""
    spans = sorted({tuple(x) for x in spans})
    out = []
    for s, e, t in spans:
        if out and out[-1][2] == t and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e, t])
    return out


def add_class_numbers(text, spans):
    """규칙 ③: '○학년 ○반 ○번'은 형식이 확실한 학교 내 학번 → 모델 판단과 상관없이 학번으로"""
    out = [x for x in spans]
    for m in CLASS_RE.finditer(text):
        out = [x for x in out if not (x[0] < m.end() and m.start() < x[1])]   # 겹치는 조각 예측은 버림
        out.append([m.start(), m.end(), "SID"])
    return sorted(out)


# 개인정보가 아닌 기술·도구 이름 (자소서 기술 스택에 자주 나옴) — 소문자로 비교
TECH_TERMS = {
    "python", "pytorch", "tensorflow", "keras", "pandas", "numpy", "scikit-learn", "sklearn", "matplotlib",
    "opencv", "java", "javascript", "typescript", "c", "c++", "c#", "r", "sql", "mysql", "postgresql", "mongodb",
    "git", "github", "gitlab", "linux", "ubuntu", "windows", "docker", "kubernetes", "aws", "gcp", "azure",
    "react", "vue", "node.js", "spring", "django", "flask", "fastapi", "gradio", "streamlit", "jupyter",
    "colab", "notion", "figma", "slack", "excel", "powerpoint", "hugging face", "huggingface", "transformers",
    "bert", "gpt", "chatgpt", "claude", "gemini", "llm", "nlp", "ai", "ml", "dl", "cnn", "rnn", "lstm", "yolo",
    "onnx", "cuda", "api", "html", "css", "php", "kotlin", "swift", "flutter", "unity", "matlab", "tableau",
}


def drop_non_pii(text, spans, allow=None):
    """규칙 ④: 기술 용어는 개인정보가 아님 + 영어 단어 중간만 잘린 조각(p[and]as)은 버린다."""
    allow = TECH_TERMS | {a.lower() for a in (allow or [])}
    out = []
    for s, e, t in spans:
        if t in ("EMAIL", "PHONE", "SID", "RRN", "ACCOUNT"):
            out.append([s, e, t])
            continue
        word = text[s:e].strip()
        if word.lower() in allow:
            continue
        inside_word = (s > 0 and text[s - 1].isascii() and text[s - 1].isalnum() and text[s].isascii()) or \
                      (e < len(text) and text[e].isascii() and text[e].isalnum() and text[e - 1].isascii())
        if inside_word:
            continue
        out.append([s, e, t])
    return out


def postprocess(text, spans, allow=None):
    spans = snap_formats(text, spans)
    spans = add_class_numbers(text, spans)
    spans = add_id_numbers(text, spans)
    spans = drop_non_pii(text, spans, allow)
    return strip_name_particles(text, spans)


def detect(tok, mdl, text, device="cpu", use_rules=True, allow=None, threshold=None):
    spans = predict_spans(tok, mdl, text, device, threshold=threshold)
    return postprocess(text, spans, allow) if use_rules else spans


def detect_with_unsure(tok, mdl, text, device="cpu", allow=None, low=0.15):
    """확실한 것(기본 판단) + 확인 필요 후보(개인정보일 확률이 low 이상이지만 기본 판단에서는 빠진 것)"""
    offsets, probs = token_probs(tok, mdl, text, device)
    id2label = {int(k): v for k, v in mdl.config.id2label.items()}
    sure = postprocess(text, decode(text, offsets, labels_at(probs, id2label)), allow)
    loose = postprocess(text, decode(text, offsets, labels_at(probs, id2label, low)), allow)
    unsure = [x for x in loose if not any(x[0] < y[1] and y[0] < x[1] for y in sure)]
    return sure, unsure


# ---------------------------------------------------------------
# 3. 정규식 기준선 (비교용: 학습 없이 규칙만)
# ---------------------------------------------------------------
SURNAMES = "김이박최정강조윤장임한오서신권황안송류홍전고문양손배백허남심"
DATE_RE = re.compile(r"(?:20\d{2}년\s?)?\d{1,2}월(?:\s?\d{1,2}일)?(?:\s?\([월화수목금토일]\))?|20\d{2}\.\d{2}\.\d{2}|20\d{2}년")
ORG_RE = re.compile(r"[가-힣A-Za-z]{1,10}(?:대학교|고등학교|중학교|초등학교|전자|자동차|공사|시청)|[가-힣]{1,4}대(?=[^가-힣]|에|를|의|와|는|가)")
ADDR_RE = re.compile(r"[가-힣]+(?:광역시|특별시|특별자치시|도)(?:\s[가-힣]+(?:시|군|구))+\s[가-힣0-9]+(?:로|길)\s?\d+(?:-\d+)?")
LOC_RE = re.compile(r"(?:[가-힣]{1,8}(?:광역시|특별시|역|광장|공원)|[가-힣]{2,8}(?:구|동))(?=[^가-힣]|에|에서|으로|로|을|를|의|$)")
# 성 + 두 글자 이름 (조사 앞)
NAME_RE = re.compile(rf"(?<![가-힣])[{SURNAMES}][가-힣]{{2}}(?=[^가-힣]|은|는|이|가|을|를|의|와|과|에게|한테|님|씨|선배|입니|$)")


def regex_baseline(text, name_dict=None):
    """학습 없이 규칙만으로 찾기. name_dict(이름 목록)를 주면 성 없는 이름도 목록에서 찾는다."""
    spans = []
    for typ, rx in (("EMAIL", EMAIL_RE), ("PHONE", PHONE_RE), ("SID", CLASS_RE), ("SID", SID_RE),
                    ("DATE", DATE_RE), ("LOC", ADDR_RE), ("ORG", ORG_RE), ("LOC", LOC_RE), ("NAME", NAME_RE)):
        for m in rx.finditer(text):
            spans.append([m.start(), m.end(), typ])
    if name_dict:
        rx = re.compile("|".join(sorted(map(re.escape, name_dict), key=len, reverse=True)))
        for m in rx.finditer(text):
            spans.append([m.start(), m.end(), "NAME"])
    # 겹치면 먼저 찾은(형식이 확실한) 것을 남긴다
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out = []
    for s, e, t in spans:
        if out and s < out[-1][1]:
            continue
        out.append([s, e, t])
    return out


# ---------------------------------------------------------------
# 4. [값|라벨] 표기 읽기 (평가② 직접 쓴 문장용)
# ---------------------------------------------------------------
MARK_RE = re.compile(r"\[([^\[\]|]+)\|(NAME|ORG|LOC|DATE|PHONE|EMAIL|SID)\]")


def parse_marked(line):
    """'[김서진|NAME]은 [한남대|ORG]에…' → (문장, 정답 위치 목록)"""
    text, spans, pos = "", [], 0
    for m in MARK_RE.finditer(line):
        text += line[pos:m.start()]
        spans.append([len(text), len(text) + len(m.group(1)), m.group(2)])
        text += m.group(1)
        pos = m.end()
    text += line[pos:]
    return text, spans


def mark(text, spans):
    t = text
    for s, e, ty in sorted(spans, key=lambda x: -x[0]):
        t = t[:s] + f"[{t[s:e]}/{ty}]" + t[e:]
    return t
