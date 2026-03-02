import os
import re
import time
import logging
from pathlib import Path
from PIL import Image
import pypdfium2 as pdfium
from vllm import LLM, SamplingParams

logger = logging.getLogger(__name__)

MODEL_NAME = "lightonai/LightOnOCR-2-1B"
INPUT_DIR = "./data/raw_dir"
OUTPUT_DIR = "./data/md_dir"


class OCRService:
    def __init__(self, model_name=MODEL_NAME):
        """
        Khởi tạo vLLM cho LightOnOCR.
        Dùng llm.generate() với raw prompt — KHÔNG dùng llm.chat()
        vì LightOnOCR không phải chat model.
        """
        print("--- Initializing vLLM OCR Engine ---")

        self.llm = LLM(
            model=model_name,
            trust_remote_code=True,
            dtype="float16",
            limit_mm_per_prompt={"image": 1},
            mm_processor_cache_gb=0,
            enable_prefix_caching=False,
            gpu_memory_utilization=0.3,
            enforce_eager=True,
        )

        self.sampling_params = SamplingParams(
            temperature=0.2,
            top_p=0.9,
            max_tokens=4096,
            stop_token_ids=[151643, 151645],   # EOS tokens cho Qwen-based models
            repetition_penalty=1.35,           # Ngăn model lặp text vô tận
        )

    @staticmethod
    def _resize_image(pil_image, max_dim=1536):
        """Resize ảnh để tăng tốc inference, giữ chất lượng chữ."""
        w, h = pil_image.size
        if max(w, h) <= max_dim:
            return pil_image
        scale = max_dim / max(w, h)
        return pil_image.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    @staticmethod
    def _remove_repetition(text, min_repeat_len=5, max_repeats=3):
        """Loại bỏ đoạn text bị lặp do model hallucinate."""
        pattern = re.compile(
            r'(.{' + str(min_repeat_len) + r',}?)\1{' + str(max_repeats) + r',}'
        )
        return pattern.sub(r'\1', text)

    def _ocr_single_image(self, pil_image) -> str:
        """OCR một ảnh PIL bằng llm.generate() + raw vision prompt."""
        processed = self._resize_image(pil_image)

        prompt = "<|vision_start|><|image_pad|><|vision_end|>"
        inputs = {
            "prompt": prompt,
            "multi_modal_data": {"image": processed},
        }

        outputs = self.llm.generate([inputs], sampling_params=self.sampling_params)
        text = outputs[0].outputs[0].text.strip()

        text = text.replace("<|im_start|>", "").replace("<|im_end|>", "")
        text = self._remove_repetition(text)
        return text

    def process_file(self, file_path):
        """Xử lý một file PDF → lưu kết quả markdown."""
        file_path = Path(file_path)
        output_path = Path(OUTPUT_DIR) / (file_path.stem + ".md")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Processing: {file_path.name}")

        try:
            pdf = pdfium.PdfDocument(file_path)
            num_pages = len(pdf)
            full_text = f"# OCR Results: {file_path.name}\n\n"

            for i in range(num_pages):
                print(f"  - Page {i+1}/{num_pages}...", end=" ", flush=True)
                start = time.perf_counter()

                page = pdf[i]
                pil_image = page.render(scale=2).to_pil()

                generated_text = self._ocr_single_image(pil_image)
                elapsed = time.perf_counter() - start
                print(f"Done ({len(generated_text)} chars, {elapsed:.1f}s)")

                full_text += f"## Page {i+1}\n\n{generated_text}\n\n---\n\n"

                pil_image.close()
                page.close()

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(full_text)

            print(f"Saved to: {output_path}")

        except Exception as e:
            print(f"\n[ERROR] Failed to process {file_path.name}: {e}")
            raise
        finally:
            if 'pdf' in locals():
                pdf.close()
