"""
최종 비교 평가: 정규식 기준선 vs 모델 단독 vs 모델 + 후처리 규칙

채점: 글자 위치 기준 개체 단위 '완전 일치' (시작·끝·종류가 모두 맞아야 정답)
  → 정규식과 모델을 같은 기준으로 비교할 수 있다.
  ('김서진'에서 '김서'만 찾으면 틀린 것)

실행 예)
  python evaluate.py --model out/stage2_roberta_v2/best                         # 평가① (data/eval_B.jsonl)
  python evaluate.py --model out/stage2_roberta_v2/best --data data/eval_real.txt   # 평가② 직접 쓴 문장
  python evaluate.py --model out/stage1_roberta/best                             # 1단계만 한 모델도 같은 방식으로

결과는 화면 + results_<데이터이름>.md 파일로 저장 (발표 표에 바로 사용)
"""
import argparse
import json
import os
from collections import defaultdict

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from pipeline import predict_spans, postprocess, regex_baseline, parse_marked, mark, token_probs, labels_at, decode
from make_student_data import GIVEN_A, GIVEN_B

TYPES = ["NAME", "ORG", "LOC", "DATE", "PHONE", "EMAIL", "SID", "RRN", "ACCOUNT"]
KOR = {"NAME": "이름", "ORG": "기관", "LOC": "장소", "DATE": "날짜", "PHONE": "전화번호", "EMAIL": "이메일", "SID": "학번",
       "RRN": "주민번호", "ACCOUNT": "계좌번호"}


def load_data(path):
    """.jsonl(자동 생성 데이터) 또는 .txt([값|라벨] 표기로 직접 쓴 문장) 읽기"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if path.endswith(".jsonl"):
                r = json.loads(line)
                rows.append((r["text"], r["spans"]))
            else:
                rows.append(parse_marked(line.strip()))
    return rows


def score(golds, preds):
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    for g, p in zip(golds, preds):
        gs, ps = {tuple(x) for x in g}, {tuple(x) for x in p}
        for x in gs & ps:
            tp[x[2]] += 1
        for x in ps - gs:
            fp[x[2]] += 1
        for x in gs - ps:
            fn[x[2]] += 1

    def prf(t, f_p, f_n):
        p = t / (t + f_p) if t + f_p else 0.0
        r = t / (t + f_n) if t + f_n else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f

    per = {t: prf(tp[t], fp[t], fn[t]) + (tp[t] + fn[t],) for t in TYPES}
    total = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    return total, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/eval_B.jsonl")
    ap.add_argument("--show_errors", type=int, default=5, help="방식별로 보여줄 틀린 문장 수")
    ap.add_argument("--curve", action="store_true", help="기준값을 바꿔 가며 재현율·정밀도 변화 표 만들기")
    args = ap.parse_args()

    rows = load_data(args.data)
    texts = [t for t, _ in rows]
    golds = [s for _, s in rows]
    print(f"평가 데이터: {args.data} ({len(rows)}문장, 개인정보 {sum(len(g) for g in golds)}개)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForTokenClassification.from_pretrained(args.model).to(device).eval()

    raw = [predict_spans(tok, mdl, t, device) for t in texts]
    systems = {
        "정규식 기준선": [regex_baseline(t) for t in texts],
        "정규식 + 이름 사전": [regex_baseline(t, name_dict=GIVEN_A + GIVEN_B) for t in texts],
        "모델 단독": raw,
        "모델 + 후처리 규칙": [postprocess(t, p) for t, p in zip(texts, raw)],
    }

    lines = [f"# 평가 결과: {os.path.basename(args.data)} ({len(rows)}문장)", "",
             f"모델: `{args.model}`  |  채점: 글자 위치 기준 개체 단위 완전 일치", "",
             "| 방식 | 재현율 | 정밀도 | F1 |", "|---|---|---|---|"]
    per_tables = {}
    for name, preds in systems.items():
        (p, r, f), per = score(golds, preds)
        lines.append(f"| {name} | {r:.3f} | {p:.3f} | {f:.3f} |")
        per_tables[name] = per

    lines += ["", "## 라벨별 재현율", "",
              "| 라벨 (개수) | " + " | ".join(systems) + " |",
              "|---|" + "---|" * len(systems)]
    for t in TYPES:
        n = per_tables["모델 단독"][t][3]
        if n == 0:
            continue
        lines.append(f"| {KOR[t]} ({n}) | " + " | ".join(f"{per_tables[s][t][1]:.3f}" for s in systems) + " |")

    lines += ["", "## 라벨별 정밀도", "",
              "| 라벨 | " + " | ".join(systems) + " |",
              "|---|" + "---|" * len(systems)]
    for t in TYPES:
        if per_tables["모델 단독"][t][3] == 0:
            continue
        lines.append(f"| {KOR[t]} | " + " | ".join(f"{per_tables[s][t][0]:.3f}" for s in systems) + " |")

    if args.curve:
        # 기준값(개인정보일 확률이 몇 이상이면 찾았다고 할지)에 따른 변화 — 모델 + 후처리 규칙
        id2label = {int(k): v for k, v in mdl.config.id2label.items()}
        cache = [token_probs(tok, mdl, t, device) for t in texts]
        lines += ["", "## 기준값에 따른 재현율·정밀도 (모델 + 후처리 규칙)", "",
                  "| 기준값 | 재현율 | 정밀도 | F1 |", "|---|---|---|---|"]
        for th in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            preds = [postprocess(t, decode(t, off, labels_at(pr, id2label, th))) for t, (off, pr) in zip(texts, cache)]
            (p, r, f), _ = score(golds, preds)
            lines.append(f"| {th} | {r:.3f} | {p:.3f} | {f:.3f} |")

    report = "\n".join(lines)
    print("\n" + report)

    # 틀린 문장 예시
    for name in ("정규식 + 이름 사전", "모델 + 후처리 규칙"):
        print(f"\n===== 틀린 문장 예시: {name} =====")
        shown = 0
        for t, g, p in zip(texts, golds, systems[name]):
            if {tuple(x) for x in g} != {tuple(x) for x in p}:
                print("  정답:", mark(t, g))
                print("  예측:", mark(t, p))
                shown += 1
                if shown >= args.show_errors:
                    break

    out = f"results_{os.path.splitext(os.path.basename(args.data))[0]}.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n결과 표 저장: {out}")


if __name__ == "__main__":
    main()
