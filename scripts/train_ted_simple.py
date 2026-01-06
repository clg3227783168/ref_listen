#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的TED训练脚本 - 只使用训练数据，无验证集
"""

import os
import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # 参数
    model_path = "models/Hunyuan-7B-Instruct"
    train_file = "Podcast-SFT-zh.jsonl"
    output_dir = "train/output/lora_ted"
    existing_lora = "train/output/lora"

    # 训练超参数
    num_epochs = 2
    batch_size = 2
    gradient_accumulation = 4
    learning_rate = 5e-5
    max_seq_length = 1500

    # LoRA配置
    lora_r = 8
    lora_alpha = 16
    lora_dropout = 0.05

    logger.info("="*60)
    logger.info("TED数据集LoRA训练")
    logger.info("="*60)

    # 加载训练数据
    logger.info(f"加载训练数据: {train_file}")
    train_data = []
    with open(train_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            # 转换为文本格式
            text = ""
            for msg in data['messages']:
                role = msg['role']
                content = msg['content']
                if role == 'system':
                    text += f"[System] {content}\n\n"
                elif role == 'user':
                    text += f"[User] {content}\n\n"
                elif role == 'assistant':
                    text += f"[Assistant] {content}\n\n"
            train_data.append({"text": text})

    logger.info(f"训练样本数: {len(train_data)}")

    # 创建数据集
    train_dataset = Dataset.from_list(train_data)

    # 加载tokenizer
    logger.info(f"加载tokenizer: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=False
    )
    tokenizer.pad_token = tokenizer.eos_token

    # 量化配置
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # 加载模型
    logger.info(f"加载模型: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    # LoRA配置
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # 应用LoRA
    model = get_peft_model(model, lora_config)

    # 如果存在现有LoRA，尝试加载权重
    if os.path.exists(existing_lora):
        adapter_file = os.path.join(existing_lora, "adapter_model.safetensors")
        if os.path.exists(adapter_file):
            logger.info(f"加载现有LoRA权重: {existing_lora}")
            try:
                from safetensors.torch import load_file
                state_dict = load_file(adapter_file)
                model.load_state_dict(state_dict, strict=False)
                logger.info("成功加载现有LoRA权重")
            except Exception as e:
                logger.warning(f"加载LoRA权重失败: {e}，将从头训练")

    model.print_trainable_parameters()

    # 训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        report_to="none",
        ddp_find_unused_parameters=False,
        eval_strategy="no",  # 不进行验证
    )

    # 定义格式化函数
    def formatting_func(example):
        return example["text"]

    # 训练器
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        formatting_func=formatting_func,
        max_seq_length=max_seq_length,
    )

    # 开始训练
    logger.info("开始训练...")
    trainer.train()

    # 保存模型
    logger.info(f"保存模型到: {output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    logger.info("训练完成！")
    logger.info(f"使用新模型: python main_stable.py --lora_path {output_dir}")

if __name__ == "__main__":
    main()