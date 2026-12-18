"""
오류 분석: 모델이 틀린 문장을 직접 보여준다 (GPU 없어도 됨, 있으면 더 빠름)

실행 예)
  python analyze_errors.py --model out/stage2_roberta_v2/best
  python analyze_errors.py --model out/stage2_roberta_v2/best --label PHONE     # 전화번호 오류만
  python analyze_errors.py --model out/stage2_roberta_v2/best --data data/eval_B.jsonl --show 30

출력
  - 오류 종류별 개수: 놓침(미탐) / 잘못 찾음(오탐) / 범위 틀림 / 종류 틀림
  - 틀린 문장 예시: 정답 [김서진/NAME] vs 예측 [김서/NAME]
  - errors_<모델폴더이름>.txt 파일에 전체 오류 저장
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def predict_spans(tok, mdl, text, device):
    """토큰 예측 → 글자 위치 [시작, 끝, 종류] 목록"""
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        ids = mdl(**enc).logits.argmax(-1)[0].tolist()
    spans, cur = [], None
    for (s, e), i in zip(offsets, ids):
        if s == e:
            continue
        while s < e and text[s] == " ":
            s += 1
        lab = mdl.config.id2label[i]
        if lab == "O":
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


def mark(text, spans):
    t = text
    for s, e, ty in sorted(spans, key=lambda x: -x[0]):
        t = t[:s] + f"[{t[s:e]}/{ty}]" + t[e:]
    return t


def classify(gold, pred):
    """개체 단위로 비교해서 오류 종류를 나눈다."""
    gset = {tuple(g) for g in gold}
    pset = {tuple(p) for p in pred}
    errors = []
    for g in gset - pset:
        overl = [p for p in pset if p[0] < g[1] and g[0] < p[1]]
        if not overl:
            errors.append(("놓침(미탐)", g[2]))
        elif any(p[2] == g[2] for p in overl):
            errors.append(("범위 틀림", g[2]))
        else:
            errors.append(("종류 틀림", g[2]))
    for p in pset - gset:
        overl = [g for g in gset if g[0] < p[1] and p[0] < g[1]]
        if not overl:
            errors.append(("잘못 찾음(오탐)", p[2]))
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/eval_B.jsonl")
    ap.add_argument("--label", default=None, help="이 라벨이 관련된 오류만 (예: PHONE, NAME)")
    ap.add_argument("--show", type=int, default=20, help="화면에 보여줄 틀린 문장 수")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForTokenClassification.from_pretrained(args.model).to(device).eval()
    rows = read_jsonl(args.data)

    counts = Counter()
    by_template = defaultdict(int)
    wrong = []
    for r in rows:
        pred = predict_spans(tok, mdl, r["text"], device)
        errs = classify(r["spans"], pred)
        if args.label:
            errs = [e for e in errs if e[1] == args.label]
        if errs:
            for e in errs:
                counts[e] += 1
            by_template[r.get("template_id", "?")] += 1
            wrong.append((r, pred, errs))

    print(f"전체 {len(rows)}문장 중 틀린 문장 {len(wrong)}개\n")
    print("[오류 종류별 개수]")
    for (kind, lab), n in counts.most_common():
        print(f"  {lab:<6} {kind:<10} {n}")
    print("\n[문장 틀별 틀린 문장 수]")
    for tid, n in sorted(by_template.items(), key=lambda x: -x[1]):
        print(f"  {tid}: {n}")

    # 같은 틀에서 나온 오류는 몇 개만 보여주기
    shown, per_tid = 0, Counter()
    print(f"\n[틀린 문장 예시] (정답 → 예측)")
    for r, pred, errs in wrong:
        tid = r.get("template_id", "?")
        if per_tid[tid] >= 3 or shown >= args.show:
            continue
        per_tid[tid] += 1
        shown += 1
        print(f"\n  ({tid}) {', '.join(f'{l} {k}' for k, l in errs)}")
        print("   정답:", mark(r["text"], r["spans"]))
        print("   예측:", mark(r["text"], pred))

    out = f"errors_{os.path.basename(os.path.dirname(os.path.normpath(args.model))) or 'model'}.txt"
    with open(out, "w", encoding="utf-8") as f:
        for r, pred, errs in wrong:
            f.write(f"({r.get('template_id', '?')}) {errs}\n")
            f.write(f"  정답: {mark(r['text'], r['spans'])}\n")
            f.write(f"  예측: {mark(r['text'], pred)}\n\n")
    print(f"\n전체 오류 목록 저장: {out}")


if __name__ == "__main__":
    main()
