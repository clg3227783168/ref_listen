#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 Claude 数据微调 Hunyuan-7B-Instruct (LoRA)
"""

import os
import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

# ========== 配置 ==========
MODEL_PATH = "models/Hunyuan-7B-Instruct"
TRAIN_FILE = "data/podcast_claude/train.jsonl"
VAL_FILE = "data/podcast_claude/val.jsonl"
OUTPUT_DIR = "train/output/claude_lora"

# LoRA 参数
LORA_R = 16  # LoRA rank (降低以节省显存)
LORA_ALPHA = 32  # LoRA alpha
LORA_DROPOUT = 0.05

# 训练参数
EPOCHS = 6  # 增加训练轮数以提高质量
BATCH_SIZE = 1  # 降低以适应 3090Ti 显存
GRADIENT_ACCUMULATION = 16  # 有效 batch = 1 * 16 = 16
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 2048  # 降低序列长度以节省显存

def load_data(filepath):
    """加载 JSONL 数据"""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return Dataset.from_list(data)

def preprocess_function(examples, tokenizer):
    """
    将数据转换为模型输入格式

    Hunyuan-7B-Instruct 的格式：
    <|im_start|>system
    {system_message}<|im_end|>
    <|im_start|>user
    {instruction}<|im_end|>
    <|im_start|>assistant
    {output}<|im_end|>
    """

    inputs = []
    labels = []

    for instruction, output in zip(examples["instruction"], examples["output"]):
        # 构建完整的对话
        text = f"<|im_start|>system\n你是一个专业的播客内容生成助手，能够根据主题生成高质量的播客对话。<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"

        # Tokenize
        tokenized = tokenizer(
            text,
            max_length=MAX_SEQ_LENGTH,
            truncation=True,
            padding=False,
            return_tensors=None
        )

        inputs.append(tokenized["input_ids"])
        labels.append(tokenized["input_ids"].copy())

    return {"input_ids": inputs, "labels": labels}

def main():
    print("=" * 60)
    print("Hunyuan-7B-Instruct 微调 (使用 Claude 数据)")
    print("=" * 60)

    # 检查模型是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"错误: 模型不存在于 {MODEL_PATH}")
        print("请先下载 Hunyuan-7B-Instruct 模型")
        return

    # 1. 加载 tokenizer 和模型
    print("\n1. 加载模型...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_fast=False
    )

    # 设置 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    # 启用梯度检查点以节省显存
    model.gradient_checkpointing_enable()

    print(f"✓ 模型加载完成")
    print(f"  - 参数量: {model.num_parameters() / 1e9:.2f}B")

    # 2. 配置 LoRA
    print("\n2. 配置 LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],  # Llama 架构
        bias="none"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 3. 加载数据
    print("\n3. 加载训练数据...")
    train_dataset = load_data(TRAIN_FILE)
    val_dataset = load_data(VAL_FILE)

    print(f"✓ 数据加载完成")
    print(f"  - 训练集: {len(train_dataset)} 样本")
    print(f"  - 验证集: {len(val_dataset)} 样本")

    # 4. 预处理数据
    print("\n4. 预处理数据...")
    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names
    )

    val_dataset = val_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=val_dataset.column_names
    )

    # 5. 配置训练参数
    print("\n5. 配置训练参数...")

    # 计算总训练步数
    total_steps = (len(train_dataset) // (BATCH_SIZE * GRADIENT_ACCUMULATION)) * EPOCHS
    warmup_steps = int(total_steps * 0.1)  # 10%的步数用于warmup

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",  # 使用余弦衰减学习率
        logging_steps=10,
        save_steps=50,
        eval_steps=50,
        save_total_limit=3,
        eval_strategy="steps",
        fp16=False,
        bf16=True,
        optim="adamw_torch",
        report_to=["none"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        weight_decay=0.01  # 添加权重衰减防止过拟合
    )

    # 6. 创建 Trainer
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator
    )

    # 7. 开始训练
    print("\n6. 开始训练...")
    print("=" * 60)
    trainer.train()

    # 8. 保存模型
    print("\n7. 保存模型...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("✓ 训练完成！")
    print(f"模型已保存至: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
