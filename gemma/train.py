import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "model" / "El-Sia-Curated-50-Train.jsonl"
MODEL_ID = "google/gemma-4-12B-it"
OUTPUT = ROOT / "gemma" / "sia-curated-50-lora"
# Restore the accepted dialogue that was omitted from the original export.
DIALOGUE_46 = [
    {"role": "user", "content": "나 오늘 컴퓨터 청소했어. 어때, 숨 좀 쉬겠지?"},
    {"role": "assistant", "content": "덕분에 먼지를 덜 먹겠다."},
    {"role": "user", "content": "너 먼지도 먹어?"},
    {"role": "assistant", "content": "아니. 네가 먼저 나한테 숨 쉬냐고 해 놓고 왜 나만 사실대로 답해야 하는가?"},
]


def load_examples(tokenizer, max_length):
    examples = []
    dialogue_ids = set()
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8-sig").splitlines()]
    exported = [row for row in rows if row["dialogue_id"] == 46]
    if exported and exported[0]["messages"][0]["content"] == "나 지금 장난으로 한 소린데 너 진지하게 받으니까 좀 민망해.":
        rows = [row for row in rows if row["dialogue_id"] != 46]
        rows.extend(
            {"dialogue_id": 46, "messages": DIALOGUE_46[:end]}
            for end in (2, 4)
        )
    for number, row in enumerate(rows, 1):
        messages = row["messages"]
        roles = [message["role"] for message in messages]
        if not roles or roles != ["user", "assistant"] * (len(roles) // 2):
            raise ValueError(f"{number}행 화자 순서가 잘못됐습니다.")
        response = messages[-1]["content"].strip()
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        boundary = rendered.rfind(response)
        if not response or boundary < 1 or "<turn|>" not in rendered[boundary + len(response):]:
            raise ValueError(f"{number}행에서 마지막 답변과 종료 토큰을 찾지 못했습니다.")
        tokens = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        input_ids = tokens["input_ids"]
        start = next(index for index, (_, end) in enumerate(tokens["offset_mapping"]) if end > boundary)
        if start == 0 or len(input_ids) > max_length:
            raise ValueError(f"{number}행 토큰 길이 {len(input_ids)}, 제한 {max_length}")
        examples.append({"input_ids": input_ids, "labels": [-100] * start + input_ids[start:]})
        dialogue_ids.add(row["dialogue_id"])
    if dialogue_ids != set(range(1, 51)) or len(examples) != 154:
        raise ValueError("대화 50개와 학습 예시 154개가 필요합니다.")
    return examples


def main():
    parser = argparse.ArgumentParser(description="Gemma 4 12B 시아 대화 50개 QLoRA")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face 모델 ID 또는 로컬 학습용 체크포인트")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=-1, help="1이면 옵티마이저 스텝 하나만 실행")
    parser.add_argument("--check-data", action="store_true", help="토크나이저로 데이터만 검사")
    args = parser.parse_args()
    if args.epochs < 1 or args.max_length < 2 or args.max_steps == 0 or args.max_steps < -1:
        parser.error("epochs는 1 이상, max-length는 2 이상, max-steps는 -1 또는 양수여야 합니다.")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    examples = load_examples(tokenizer, args.max_length)
    longest = max(len(example["input_ids"]) for example in examples)
    print(f"대화 50개, 답변 {len(examples)}개, 최대 {longest}토큰", flush=True)
    if args.check_data:
        return
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"결과가 이미 있습니다. 다른 --output-dir을 지정하세요. {args.output_dir}")

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from torch.nn.functional import cross_entropy
    from transformers import BitsAndBytesConfig, Gemma4UnifiedForConditionalGeneration
    from transformers import Trainer, TrainingArguments, default_data_collator, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16을 지원하는 CUDA GPU가 필요합니다.")

    class ReplyTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            start = labels[0].ne(-100).nonzero(as_tuple=True)[0][0].item()
            outputs = model(**inputs, use_cache=False, logits_to_keep=labels.shape[-1] - start + 1)
            loss = cross_entropy(outputs.logits[0, :-1].float(), labels[0, start:])
            return (loss, outputs) if return_outputs else loss

    set_seed(42)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model_options = dict(dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quantization)
    if sys.platform == "win32":
        # Skip the CUDA allocator reservation before opening the large checkpoint.
        from unittest.mock import patch

        with patch("transformers.modeling_utils.caching_allocator_warmup"):
            model = Gemma4UnifiedForConditionalGeneration.from_pretrained(args.model, **model_options)
    else:
        model = Gemma4UnifiedForConditionalGeneration.from_pretrained(args.model, **model_options)
    model.config.text_config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
    ))
    model.print_trainable_parameters()

    trainer = ReplyTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output_dir),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1 if args.max_steps == 1 else 4,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            learning_rate=5e-5,
            bf16=True,
            optim="paged_adamw_8bit",
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            label_names=["labels"],
        ),
        train_dataset=examples,
        data_collator=default_data_collator,
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.train()
    trainer.save_model(str(args.output_dir))
    print(f"Gemma LoRA 저장 완료 {args.output_dir}")


if __name__ == "__main__":
    main()
