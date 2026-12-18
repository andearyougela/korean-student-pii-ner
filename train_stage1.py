"""
1단계 학습: KLUE-NER로 '이름·기관·장소·날짜' 찾는 기본기 익히기

실행 예)
  python train_stage1.py                          # 기본: klue/roberta-base
  python train_stage1.py --model monologg/koelectra-base-v3-discriminator --out out/stage1_koelectra

필요 라이브러리: torch(GPU용), transformers, datasets, seqeval, accelerate
"""
import argparse
import dataclasses
import math
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report

# ---------------------------------------------------------------
# 1. 우리 프로젝트 라벨 (7종 × B/I + O = 15개)
#    1단계에서는 KLUE에 있는 4종만 등장하지만, 2단계에서 그대로 이어서
#    학습할 수 있도록 처음부터 15개 전부 만들어 둔다.
# ---------------------------------------------------------------
TYPES = ["NAME", "ORG", "LOC", "DATE", "PHONE", "EMAIL", "SID"]  # 이름, 기관, 주소·장소, 날짜, 전화번호, 이메일, 학번
LABELS = ["O"] + [f"{p}-{t}" for t in TYPES for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

# KLUE 라벨 → 우리 라벨 (시간 TI, 수량 QT는 개인정보가 아니라서 O)
KLUE_MAP = {"PS": "NAME", "OG": "ORG", "LC": "LOC", "DT": "DATE", "TI": None, "QT": None}


def convert_klue_tag(tag: str) -> str:
    if tag == "O":
        return "O"
    prefix, ktype = tag.split("-")
    ours = KLUE_MAP.get(ktype)
    return "O" if ours is None else f"{prefix}-{ours}"


def load_klue_ner():
    # 허깅페이스 저장소 이름이 바뀐 적이 있어서 두 가지를 차례로 시도
    for name in ("klue/klue", "klue"):
        try:
            return load_dataset(name, "ner")
        except Exception as e:
            print(f"[알림] '{name}' 불러오기 실패 → 다음 이름 시도 ({e.__class__.__name__})")
    raise RuntimeError("KLUE-NER을 내려받지 못했습니다. 인터넷/방화벽을 확인하세요.")


# ---------------------------------------------------------------
# 2. 글자 단위 라벨 → 토큰(단어 조각) 단위 라벨로 맞추기
#    KLUE는 글자마다 정답이 달려 있고, 모델은 단어 조각 단위로 읽는다.
#    각 조각이 시작하는 글자의 라벨을 그 조각의 라벨로 쓴다.
# ---------------------------------------------------------------
def build_char_labels(tokens, tag_ids, klue_names):
    text, char_labels = "", []
    for tok, tid in zip(tokens, tag_ids):
        tok = tok.replace("\xa0", " ")
        tag = convert_klue_tag(klue_names[tid])
        for k, _ in enumerate(tok):
            if k > 0 and tag.startswith("B-"):
                char_labels.append("I-" + tag[2:])
            else:
                char_labels.append(tag)
        text += tok
    return text, char_labels


def make_tokenize_fn(tokenizer, klue_names, max_len):
    def fn(batch):
        texts, all_char_labels = [], []
        for toks, tags in zip(batch["tokens"], batch["ner_tags"]):
            t, cl = build_char_labels(toks, tags, klue_names)
            texts.append(t)
            all_char_labels.append(cl)

        enc = tokenizer(texts, truncation=True, max_length=max_len, return_offsets_mapping=True)
        labels = []
        for text, char_labels, offsets in zip(texts, all_char_labels, enc["offset_mapping"]):
            row = []
            for start, end in offsets:
                if start == end:            # [CLS], [SEP] 같은 특수 토큰 → 채점 제외
                    row.append(-100)
                    continue
                while start < end and text[start] == " ":
                    start += 1
                row.append(LABEL2ID[char_labels[start]] if start < end else LABEL2ID["O"])
            labels.append(row)
        enc["labels"] = labels
        enc.pop("offset_mapping")
        return enc
    return fn


# ---------------------------------------------------------------
# 3. 평가 지표: 재현율(recall), 정밀도(precision), F1 — 개체 단위
# ---------------------------------------------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    y_true, y_pred = [], []
    for p_row, l_row in zip(preds, labels):
        t, p = [], []
        for pi, li in zip(p_row, l_row):
            if li == -100:
                continue
            t.append(ID2LABEL[int(li)])
            p.append(ID2LABEL[int(pi)])
        y_true.append(t)
        y_pred.append(p)
    return {
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="klue/roberta-base")
    ap.add_argument("--out", default="out/stage1_roberta")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--quick", action="store_true", help="동작 확인용: 데이터 일부만 써서 몇 분 안에 끝냄")
    args = ap.parse_args()

    print("GPU 사용 가능:", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU로 실행됨(매우 느림)")

    ds = load_klue_ner()
    klue_names = ds["train"].features["ner_tags"].feature.names
    print("KLUE 원래 라벨:", klue_names)
    print("문장 수 → 학습:", len(ds["train"]), "/ 검증:", len(ds["validation"]))

    if args.quick:
        ds["train"] = ds["train"].select(range(2000))
        ds["validation"] = ds["validation"].select(range(500))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tok_fn = make_tokenize_fn(tokenizer, klue_names, args.max_len)
    cols = ds["train"].column_names
    tokenized = ds.map(tok_fn, batched=True, remove_columns=cols)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )

    # 전체 학습 스텝의 10%를 '천천히 출발(warmup)' 구간으로 사용
    total_steps = math.ceil(len(tokenized["train"]) / args.batch) * args.epochs
    warmup_steps = int(total_steps * 0.1)

    targ_kwargs = dict(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    # transformers 버전마다 쓸 수 있는 설정 이름이 조금씩 달라서,
    # 설치된 버전이 모르는 설정은 자동으로 빼고 알려준다.
    known = {f.name for f in dataclasses.fields(TrainingArguments)}
    dropped = [k for k in targ_kwargs if k not in known]
    if dropped:
        print("[알림] 이 transformers 버전에서 지원하지 않아 뺀 설정:", dropped)
    targs = TrainingArguments(**{k: v for k, v in targ_kwargs.items() if k in known})

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    print("\n===== 검증 데이터 최종 점수 =====")
    print(trainer.evaluate())

    # 라벨 종류별 점수
    pred = trainer.predict(tokenized["validation"])
    preds = np.argmax(pred.predictions, axis=-1)
    y_true, y_pred = [], []
    for p_row, l_row in zip(preds, pred.label_ids):
        y_true.append([ID2LABEL[int(l)] for l in l_row if l != -100])
        y_pred.append([ID2LABEL[int(p)] for p, l in zip(p_row, l_row) if l != -100])
    print(classification_report(y_true, y_pred, digits=4))

    best_dir = f"{args.out}/best"
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    print("모델 저장 위치:", best_dir)

    # 예시 문장으로 확인
    demo(best_dir, "김서진은 2026년 11월 한남대에서 자연어처리 발표를 했다.")


def demo(model_dir, sentence):
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForTokenClassification.from_pretrained(model_dir)
    mdl.eval()
    enc = tok(sentence, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    with torch.no_grad():
        ids = mdl(**enc).logits.argmax(-1)[0].tolist()
    print("\n예시:", sentence)
    for (s, e), i in zip(offsets, ids):
        if s == e:
            continue
        print(f"  {sentence[s:e]:<8} → {mdl.config.id2label[i]}")


if __name__ == "__main__":
    main()
