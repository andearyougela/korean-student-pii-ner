"""
2단계 학습: 1단계 모델을 학생 문서 데이터로 이어서 학습 (새 라벨 전화번호·이메일·학번 + 학생 문서 말투)
+ 평가만 하는 모드도 있음 (1단계만 한 모델 vs 1·2단계 모델 비교용)

먼저 make_student_data.py 를 실행해서 data/ 폴더를 만들어 두세요.

실행 예)
  # 2단계 학습 (클루 로버타)
  python train_stage2.py --init out/stage1_roberta/best --out out/stage2_roberta
  # 2단계 학습 (코일렉트라)
  python train_stage2.py --init out/stage1_koelectra/best --out out/stage2_koelectra
  # 평가만: 1단계 모델이 학생 문서에서 얼마나 하는지
  python train_stage2.py --init out/stage1_roberta/best --eval_only
"""
import argparse
import dataclasses
import json
import math
import random

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)
from seqeval.metrics import classification_report

# 1단계 코드에서 라벨 정의와 채점 함수를 그대로 가져온다 (같은 폴더에 있어야 함)
from train_stage1 import (
    LABELS, LABEL2ID, ID2LABEL, compute_metrics, load_klue_ner, build_char_labels,
)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def spans_to_char_labels(text, spans):
    """[시작, 끝, 종류] 정답 → 글자마다 B-/I-/O"""
    labels = ["O"] * len(text)
    for s, e, t in spans:
        labels[s] = f"B-{t}"
        for k in range(s + 1, e):
            labels[k] = f"I-{t}"
    return labels


def encode(tokenizer, texts, char_labels_list, max_len):
    """글자 라벨 → 토큰 라벨 (1단계와 같은 규칙: 토큰이 시작하는 글자의 라벨)"""
    enc = tokenizer(texts, truncation=True, max_length=max_len, return_offsets_mapping=True)
    all_labels = []
    for text, char_labels, offsets in zip(texts, char_labels_list, enc["offset_mapping"]):
        row = []
        for start, end in offsets:
            if start == end:
                row.append(-100)
                continue
            while start < end and text[start] == " ":
                start += 1
            row.append(LABEL2ID[char_labels[start]] if start < end else LABEL2ID["O"])
        all_labels.append(row)
    enc["labels"] = all_labels
    enc.pop("offset_mapping")
    return Dataset.from_dict(dict(enc))


def student_dataset(tokenizer, rows, max_len):
    texts = [r["text"] for r in rows]
    cls = [spans_to_char_labels(r["text"], r["spans"]) for r in rows]
    return encode(tokenizer, texts, cls, max_len)


def klue_sample(tokenizer, n, max_len, seed=0):
    """앞에서 배운 걸 잊지 않도록 KLUE 문장 일부를 섞는다."""
    ds = load_klue_ner()["train"]
    names = ds.features["ner_tags"].feature.names
    idx = random.Random(seed).sample(range(len(ds)), min(n, len(ds)))
    texts, cls = [], []
    for i in idx:
        t, cl = build_char_labels(ds[i]["tokens"], ds[i]["ner_tags"], names)
        texts.append(t)
        cls.append(cl)
    return encode(tokenizer, texts, cls, max_len)


def report(trainer, dataset, title):
    pred = trainer.predict(dataset)
    preds = np.argmax(pred.predictions, axis=-1)
    y_true, y_pred = [], []
    for p_row, l_row in zip(preds, pred.label_ids):
        y_true.append([ID2LABEL[int(l)] for l in l_row if l != -100])
        y_pred.append([ID2LABEL[int(p)] for p, l in zip(p_row, l_row) if l != -100])
    m = pred.metrics
    print(f"\n===== {title} =====")
    print(f"재현율 {m.get('test_recall', 0):.4f} | 정밀도 {m.get('test_precision', 0):.4f} | F1 {m.get('test_f1', 0):.4f}")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="1단계 모델 폴더 (예: out/stage1_roberta/best)")
    ap.add_argument("--out", default="out/stage2")
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--klue_mix", type=int, default=3000, help="함께 섞을 KLUE 문장 수 (0이면 안 섞음)")
    ap.add_argument("--eval_only", action="store_true", help="학습 없이 평가만")
    args = ap.parse_args()

    print("GPU 사용 가능:", torch.cuda.is_available())
    tokenizer = AutoTokenizer.from_pretrained(args.init)
    model = AutoModelForTokenClassification.from_pretrained(args.init)

    train_rows = read_jsonl(f"{args.data}/train_A.jsonl")
    dev_rows = read_jsonl(f"{args.data}/dev_A.jsonl")
    eval_rows = read_jsonl(f"{args.data}/eval_B.jsonl")
    dev_ds = student_dataset(tokenizer, dev_rows, args.max_len)
    eval_ds = student_dataset(tokenizer, eval_rows, args.max_len)

    train_ds = None
    if not args.eval_only:
        from datasets import concatenate_datasets
        train_ds = student_dataset(tokenizer, train_rows, args.max_len)
        if args.klue_mix > 0:
            train_ds = concatenate_datasets([train_ds, klue_sample(tokenizer, args.klue_mix, args.max_len)])
        train_ds = train_ds.shuffle(seed=42)
        print(f"학습 문장 수: {len(train_ds)} (학생 문서 {len(train_rows)} + KLUE {args.klue_mix})")

    total_steps = math.ceil((len(train_ds) if train_ds else 1) / args.batch) * args.epochs
    targ_kwargs = dict(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=int(total_steps * 0.1),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    if args.eval_only:
        targ_kwargs.update(eval_strategy="no", save_strategy="no", load_best_model_at_end=False)
    known = {f.name for f in dataclasses.fields(TrainingArguments)}
    targs = TrainingArguments(**{k: v for k, v in targ_kwargs.items() if k in known})

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=dev_ds,          # 학습 중 확인은 그룹 A의 다른 문장으로
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )

    if not args.eval_only:
        trainer.train()
        best_dir = f"{args.out}/best"
        trainer.save_model(best_dir)
        tokenizer.save_pretrained(best_dir)
        print("모델 저장 위치:", best_dir)

    report(trainer, dev_ds, "확인용 (그룹 A, 학습 때 본 문장 틀)")
    report(trainer, eval_ds, "평가① 새 유형 (그룹 B, 처음 보는 문장 틀 + 처음 보는 이름)")


if __name__ == "__main__":
    main()
