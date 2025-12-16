from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# ==========================================
# 1. 설정 (Configuration)
# ==========================================
max_seq_length = 2048 # 토큰 길이 (길면 메모리 많이 먹음)
dtype = None # None으로 두면 자동 감지 (Float16 or Bfloat16)
load_in_4bit = True # 4bit 양자화 (메모리 절약의 핵심!)

model_name = "models/Qwen2.5-1.5B-Instruct" # 01_setup.py에서 받은 모델 경로
output_dir = "models/tuned_adapter" # 학습된 LoRA 어댑터 저장 경로
data_path = "data/processed/train_dataset.jsonl" # 02_preprocess.py에서 만든 데이터

# ==========================================
# 2. 모델 및 토크나이저 로드 (Unsloth 최적화)
# ==========================================
print("🚀 모델 로드 중 (4-bit QLoRA)...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)

# Qwen2.5용 LoRA 어댑터 설정
model = FastLanguageModel.get_peft_model(
    model,
    r=16, # LoRA Rank (클수록 파라미터 많아짐, 보통 8~64 사용)
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0, # 최적화를 위해 0 권장
    bias="none",
    use_gradient_checkpointing="unsloth", # 메모리 절약 기술
    random_state=3407,
)

# ==========================================
# 3. 데이터셋 준비 및 포맷팅
# ==========================================
print("📂 데이터셋 로드 중...")
dataset = load_dataset("json", data_files=data_path, split="train")

# Chat Template 적용 함수
# Qwen의 <|im_start|>user... 포맷으로 변환해줍니다.
def formatting_prompts_func(examples):
    convos = examples["messages"]
    texts = [tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False) for convo in convos]
    return {"text": texts}

dataset = dataset.map(formatting_prompts_func, batched=True)

# ==========================================
# 4. 학습 시작 (Trainer 설정)
# ==========================================
print("🔥 학습 시작!")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    dataset_num_proc=2,
    packing=False, # True면 여러 데이터를 하나로 합쳐서 학습 (속도 향상)
    args=TrainingArguments(
        per_device_train_batch_size=2, # GPU 메모리에 따라 조절 (터지면 1로 줄이세요)
        gradient_accumulation_steps=4, # 배치 사이즈가 작을 때 보완하는 방법
        warmup_steps=5,
        max_steps=60, # 테스트용이라 짧게 설정 (실전은 Epoch 단위로 설정)
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit", # 8bit 옵티마이저로 메모리 추가 절약
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir="outputs",
    ),
)

trainer_stats = trainer.train()

# ==========================================
# 5. 저장 (LoRA Adapter)
# ==========================================
print(f"💾 학습 완료! 어댑터 저장 경로: {output_dir}")
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print("🎉 파인튜닝 프로세스 종료.")