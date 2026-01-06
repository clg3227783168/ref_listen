"""
Hunyuan Model Client for AI Podcast Generation
Supports FP16/INT8 inference with automatic OOM fallback
"""

import os
import time
import yaml
import torch
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Iterator
from threading import Thread
from queue import Queue

from pydantic import BaseModel, Field
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TextIteratorStreamer,
    GenerationConfig,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelConfig(BaseModel):
    """Configuration for Hunyuan Model"""
    model_path: str = Field(default="models/Hunyuan-7B-Instruct")
    dtype: str = Field(default="fp16")
    device_map: str = Field(default="auto")
    use_chat_template: bool = Field(default=True)
    max_input_tokens: int = Field(default=4096)

    # Default generation parameters
    default_gen: Dict[str, Any] = Field(default_factory=lambda: {
        "max_new_tokens": 900,
        "temperature": 0.7,
        "top_p": 0.95,
        "repetition_penalty": 1.05,
        "num_beams": 1,
        "do_sample": True,
    })

    # Stop words
    stop_words: List[str] = Field(default_factory=lambda: [
        "</s>", "用户：", "User:", "[INST]", "[/INST]", "助手：", "Assistant:"
    ])

    # Runtime settings
    seed: int = Field(default=42)
    timeout_seconds: int = Field(default=120)
    retry_on_failure: bool = Field(default=True)
    max_retries: int = Field(default=1)

    # Performance settings
    enable_tf32: bool = Field(default=True)
    matmul_precision: str = Field(default="high")
    int8_threshold: float = Field(default=6.0)
    load_in_8bit_fallback: bool = Field(default=True)

    # Logging
    verbose: bool = Field(default=True)
    log_memory_usage: bool = Field(default=True)

    # LoRA settings
    use_lora: bool = Field(default=False)
    lora_path: Optional[str] = Field(default=None)

    # System prompt - 添加全局系统提示
    system_prompt_default: str = Field(default=(
        "只用中文回答；不要输出<think>内容；严格按指定格式输出。"
        "若信息不确定请标注[待核]，引用类表述标注[需引用]。"
        "你是一个专业的AI播客助手，擅长生成有深度、引发思考的内容。"
        "请以专业、理性、富有洞察力的方式展开讨论。"
        "注重逻辑性、准确性和启发性，帮助听众深入理解主题。"
    ))


class HunyuanClient:
    """Hunyuan Model Client for local inference"""

    def __init__(self, config_path: Optional[str] = None):
        """Initialize Hunyuan Client

        Args:
            config_path: Path to YAML config file (default: config/model.yaml)
        """
        self.config = self._load_config(config_path)
        self.model = None
        self.tokenizer = None
        self.runtime_mode = None
        self.device = None

        # Set up PyTorch optimizations
        if self.config.enable_tf32 and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision(self.config.matmul_precision)

        # Initialize model
        self._load_model()

    def _load_config(self, config_path: Optional[str] = None) -> ModelConfig:
        """Load configuration from YAML file"""
        if config_path is None:
            # Try to find config relative to project root
            possible_paths = [
                Path("config/model.yaml"),
                Path(__file__).parent.parent / "config" / "model.yaml",
            ]
            for path in possible_paths:
                if path.exists():
                    config_path = str(path)
                    break
            else:
                logger.warning("No config file found, using defaults")
                return ModelConfig()

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)
                return ModelConfig(**config_dict)
        except Exception as e:
            logger.warning(f"Failed to load config from {config_path}: {e}, using defaults")
            return ModelConfig()

    def _get_memory_usage(self) -> str:
        """Get current GPU memory usage"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            return f"Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB"
        return "CPU mode"

    def _load_model(self):
        """Load model with automatic fallback to INT8 on OOM"""
        model_path = self.config.model_path

        # Ensure model path exists
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found at {model_path}")

        logger.info(f"Loading model from {model_path}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False
        )

        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Try loading with FP16 first
        if self.config.dtype == "fp16" and self.device == "cuda":
            try:
                logger.info("Attempting to load model in FP16...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16,
                    device_map=self.config.device_map,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                )
                self.runtime_mode = "fp16"
                logger.info(f"✓ Model loaded in FP16 mode | {self._get_memory_usage()}")

            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" in str(e).lower() and self.config.load_in_8bit_fallback:
                    logger.warning(f"FP16 loading failed due to OOM, falling back to INT8...")
                    torch.cuda.empty_cache()
                    self._load_model_int8()
                else:
                    raise e
        else:
            # Load in INT8 directly if specified or CPU mode
            self._load_model_int8()

        # Load LoRA adapter if specified
        if self.config.use_lora and self.config.lora_path:
            self._load_lora_adapter()

    def _load_lora_adapter(self):
        """Load LoRA adapter on top of base model"""
        try:
            from peft import PeftModel

            lora_path = self.config.lora_path
            if not Path(lora_path).exists():
                logger.warning(f"LoRA path not found: {lora_path}, skipping LoRA loading")
                return

            logger.info(f"Loading LoRA adapter from {lora_path}...")
            self.model = PeftModel.from_pretrained(self.model, lora_path)
            logger.info("✓ LoRA adapter loaded successfully")

        except ImportError:
            logger.error("peft library not installed. Install with: pip install peft")
            raise
        except Exception as e:
            logger.error(f"Failed to load LoRA adapter: {e}")
            raise

    def _load_model_int8(self):
        """Load model in INT8 quantized mode"""
        model_path = self.config.model_path

        try:
            if self.device == "cuda":
                logger.info("Loading model in INT8 (8-bit quantized) mode...")
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_threshold=self.config.int8_threshold,
                    bnb_4bit_compute_dtype=torch.float16,
                )

                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    quantization_config=quantization_config,
                    device_map=self.config.device_map,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                )
                self.runtime_mode = "int8"
                logger.info(f"✓ Model loaded in INT8 mode | {self._get_memory_usage()}")
            else:
                # CPU mode
                logger.info("Loading model in CPU mode...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float32,
                    device_map="cpu",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                )
                self.runtime_mode = "cpu"
                logger.info("✓ Model loaded in CPU mode")

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            logger.error("Suggestions:")
            logger.error("1. Check if model files are complete")
            logger.error("2. Try reducing max_new_tokens in config")
            logger.error("3. Ensure CUDA is properly installed for GPU mode")
            raise e

    def _prepare_input(self, prompt: str, system_prompt: Optional[str] = None) -> torch.Tensor:
        """Prepare input with chat template or fallback format"""
        if system_prompt is None:
            system_prompt = self.config.system_prompt_default

        # Try to use chat template
        if self.config.use_chat_template and hasattr(self.tokenizer, 'apply_chat_template'):
            try:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ]
                input_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            except Exception as e:
                logger.warning(f"Chat template failed: {e}, using fallback format")
                input_text = f"{system_prompt}\n\n用户：{prompt}\n助手："
        else:
            # Fallback format
            input_text = f"{system_prompt}\n\n用户：{prompt}\n助手："

        # Tokenize
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=self.config.max_input_tokens,
            truncation=True,
            padding=False
        )

        # Remove token_type_ids if present (not needed for Hunyuan model)
        if 'token_type_ids' in inputs:
            del inputs['token_type_ids']

        # Log if truncation occurred
        if len(inputs['input_ids'][0]) >= self.config.max_input_tokens:
            logger.warning(f"Input truncated to {self.config.max_input_tokens} tokens")

        return inputs

    def _extract_assistant_response(self, generated_text: str) -> str:
        """Extract assistant's response from generated text"""

        # First, check for CoT thinking patterns (Hunyuan specific)
        if "<think>" in generated_text and "</think>" in generated_text:
            # Extract content after </think> tag
            parts = generated_text.split("</think>")
            if len(parts) > 1:
                response = parts[1].strip()
                # If there's an <answer> tag, extract from it
                if "<answer>" in response:
                    response = response.split("<answer>")[-1]
                    if "</answer>" in response:
                        response = response.split("</answer>")[0]
                    return response.strip()
                return response.strip()

        # Check for <answer> tag without <think>
        if "<answer>" in generated_text:
            parts = generated_text.split("<answer>")
            if len(parts) > 1:
                response = parts[1]
                if "</answer>" in response:
                    response = response.split("</answer>")[0]
                return response.strip()

        # Common patterns to split on
        split_patterns = ["助手：", "Assistant:", "助手:", "[/INST]"]

        for pattern in split_patterns:
            if pattern in generated_text:
                parts = generated_text.split(pattern)
                if len(parts) > 1:
                    # Get the last occurrence
                    response = parts[-1].strip()
                    # Remove CoT tags if present
                    if "<think>" in response:
                        response = response.split("<think>")[0].strip()
                    return response

        # If no pattern found, try to extract after user prompt
        if "用户：" in generated_text or "User:" in generated_text:
            # Find the last occurrence of user marker
            for marker in ["用户：", "User:"]:
                if marker in generated_text:
                    parts = generated_text.rsplit(marker, 1)
                    if len(parts) > 1:
                        # Get everything after the user prompt
                        response = parts[1]
                        # Remove system prompt if it appears
                        if "你是一个专业的AI播客助手" in response:
                            # Try to extract after the actual user question
                            lines = response.split('\n')
                            # Find where the actual response starts
                            for i, line in enumerate(lines):
                                if not line.strip() or i > 3:
                                    continue
                                if not any(keyword in line for keyword in ["你是", "请以", "注重"]):
                                    response = '\n'.join(lines[i:])
                                    break
                        # Remove any leading/trailing whitespace
                        return response.strip()

        # Fallback: return the generated text as-is
        return generated_text.strip()

    def _apply_stop_words(self, text: str, stop_words: Optional[List[str]] = None) -> str:
        """Apply stop word truncation to generated text"""
        if stop_words is None:
            stop_words = self.config.stop_words

        for stop_word in stop_words:
            if stop_word in text:
                text = text.split(stop_word)[0]
                break

        return text.strip()

    def _postprocess(self, text: str, cot_mode: str = "drop_think") -> str:
        """后处理：移除<think>标签和其他清理

        Args:
            text: 原始文本
            cot_mode: 处理模式，"drop_think"表示移除思考链

        Returns:
            处理后的文本
        """
        if cot_mode == "drop_think":
            # 移除 <think>...</think> 标签及其内容
            import re
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
            # 如果有 <answer> 标签，提取其内容
            if '<answer>' in text:
                match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
                if match:
                    text = match.group(1)

        # 清理多余空行
        lines = text.split('\n')
        cleaned_lines = [line for line in lines if line.strip()]
        text = '\n'.join(cleaned_lines)

        return text.strip()

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        num_beams: Optional[int] = None,
        stop_words: Optional[List[str]] = None,
        seed: Optional[int] = None,
        no_repeat_ngram_size: Optional[int] = None,  # 【热修v2-5】反复用词抑制
    ) -> str:
        """Generate text response (non-streaming)

        Args:
            prompt: User prompt
            system_prompt: System prompt (uses default if None)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            repetition_penalty: Repetition penalty
            num_beams: Number of beams for beam search
            stop_words: List of stop words
            seed: Random seed
            no_repeat_ngram_size: Size of ngrams to prevent repetition (default: 3)

        Returns:
            Generated assistant response text
        """
        # Use defaults from config if not specified
        gen_params = self.config.default_gen.copy()
        if max_new_tokens is not None:
            gen_params['max_new_tokens'] = max_new_tokens
        if temperature is not None:
            gen_params['temperature'] = temperature
        if top_p is not None:
            gen_params['top_p'] = top_p
        if repetition_penalty is not None:
            gen_params['repetition_penalty'] = repetition_penalty
        if num_beams is not None:
            gen_params['num_beams'] = num_beams
        # 【热修v2-5】添加no_repeat_ngram_size支持
        if no_repeat_ngram_size is None:
            no_repeat_ngram_size = 3  # 默认值
        gen_params['no_repeat_ngram_size'] = no_repeat_ngram_size

        # Set seed
        if seed is None:
            seed = self.config.seed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        # Prepare input
        inputs = self._prepare_input(prompt, system_prompt)

        # Move to device
        if self.device == "cuda":
            inputs = {k: v.cuda() for k, v in inputs.items()}

        # Generate with timeout and retry
        max_attempts = self.config.max_retries + 1 if self.config.retry_on_failure else 1

        for attempt in range(max_attempts):
            try:
                start_time = time.time()

                # Configure generation
                generation_config = GenerationConfig(
                    max_new_tokens=gen_params['max_new_tokens'],
                    temperature=gen_params['temperature'],
                    top_p=gen_params['top_p'],
                    repetition_penalty=gen_params['repetition_penalty'],
                    num_beams=gen_params['num_beams'],
                    do_sample=gen_params.get('do_sample', gen_params['num_beams'] == 1),
                    no_repeat_ngram_size=gen_params.get('no_repeat_ngram_size', 0),  # 【热修v2-5】
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

                # Generate
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        generation_config=generation_config,
                    )

                # Decode
                generated_text = self.tokenizer.decode(
                    outputs[0],
                    skip_special_tokens=True
                )

                # Extract assistant response
                response = self._extract_assistant_response(generated_text)

                # Apply stop words
                response = self._apply_stop_words(response, stop_words)

                # 应用后处理：移除<think>标签等
                response = self._postprocess(response, cot_mode="drop_think")

                elapsed = time.time() - start_time
                if self.config.verbose:
                    logger.info(f"Generation completed in {elapsed:.2f}s ({len(response)} chars)")

                return response

            except Exception as e:
                logger.error(f"Generation attempt {attempt + 1} failed: {e}")

                if attempt < max_attempts - 1:
                    # Retry with adjusted parameters
                    logger.info("Retrying with adjusted parameters...")
                    time.sleep(1.5)
                    gen_params['max_new_tokens'] = int(gen_params['max_new_tokens'] * 0.85)
                    gen_params['temperature'] = min(gen_params['temperature'] + 0.05, 1.0)
                else:
                    raise e

    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop_words: Optional[List[str]] = None,
        seed: Optional[int] = None,
        no_repeat_ngram_size: Optional[int] = None,  # 【热修v2-5】反复用词抑制
    ) -> Iterator[str]:
        """Generate text response (streaming)

        Args:
            Same as generate()

        Yields:
            Generated text chunks
        """
        # Use defaults from config if not specified
        gen_params = self.config.default_gen.copy()
        if max_new_tokens is not None:
            gen_params['max_new_tokens'] = max_new_tokens
        if temperature is not None:
            gen_params['temperature'] = temperature
        if top_p is not None:
            gen_params['top_p'] = top_p
        if repetition_penalty is not None:
            gen_params['repetition_penalty'] = repetition_penalty
        # 【热修v2-5】添加no_repeat_ngram_size支持
        if no_repeat_ngram_size is None:
            no_repeat_ngram_size = 3
        gen_params['no_repeat_ngram_size'] = no_repeat_ngram_size

        # Set seed
        if seed is None:
            seed = self.config.seed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        # Prepare input
        inputs = self._prepare_input(prompt, system_prompt)

        # Move to device
        if self.device == "cuda":
            inputs = {k: v.cuda() for k, v in inputs.items()}

        # Create streamer
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_special_tokens=True,
            skip_prompt=True
        )

        # Configure generation
        generation_config = GenerationConfig(
            max_new_tokens=gen_params['max_new_tokens'],
            temperature=gen_params['temperature'],
            top_p=gen_params['top_p'],
            repetition_penalty=gen_params['repetition_penalty'],
            num_beams=1,  # Streaming only works with beam size 1
            do_sample=True,
            no_repeat_ngram_size=gen_params.get('no_repeat_ngram_size', 0),  # 【热修v2-5】
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        # Start generation in thread
        generation_kwargs = dict(
            **inputs,
            generation_config=generation_config,
            streamer=streamer,
        )

        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        # Stream output
        generated_text = ""
        for chunk in streamer:
            generated_text += chunk

            # Check for stop words
            if stop_words:
                for stop_word in stop_words:
                    if stop_word in generated_text:
                        # Stop streaming if stop word found
                        return

            yield chunk

    def warmup(self):
        """Warm up the model with a short generation"""
        if self.config.verbose:
            logger.info("Warming up model...")

        try:
            _ = self.generate(
                "你好",
                max_new_tokens=2,
                temperature=0.1
            )
            logger.info("✓ Model warmed up successfully")
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")


def main():
    """CLI interface for testing the client"""
    import argparse

    parser = argparse.ArgumentParser(description="Hunyuan Model Client CLI")
    parser.add_argument(
        "--prompt",
        type=str,
        default="简述生成式AI的两条争议与一种可行的缓解路径",
        help="Prompt for generation"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming generation"
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Perform warmup before generation"
    )

    args = parser.parse_args()

    # Initialize client
    print("Initializing Hunyuan Client...")
    client = HunyuanClient(config_path=args.config)

    print(f"Runtime Mode: {client.runtime_mode}")
    print(f"Memory Usage: {client._get_memory_usage()}")
    print("-" * 50)

    # Warmup if requested
    if args.warmup:
        client.warmup()
        print("-" * 50)

    # Generate
    print(f"Prompt: {args.prompt}")
    print("-" * 50)
    print("Generating response...")

    start_time = time.time()

    if args.stream:
        print("Response (streaming):")
        for chunk in client.generate_stream(
            args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature
        ):
            print(chunk, end="", flush=True)
        print()
    else:
        response = client.generate(
            args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature
        )
        print("Response:")
        print(response)

    elapsed = time.time() - start_time
    print("-" * 50)
    print(f"Generation took {elapsed:.2f} seconds")
    print(f"Response length: {len(response) if not args.stream else 'N/A'} characters")


if __name__ == "__main__":
    main()