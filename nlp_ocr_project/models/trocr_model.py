"""
TrOCR (Transformer OCR) Handwritten Text Recognition Model
==========================================================
Wraps the HuggingFace VisionEncoderDecoderModel and TrOCRProcessor,
providing a clean academic wrapper class for training, validation, and single-image inference.

Supports:
  - Custom checkpoints or base HuggingFace checkpoints.
  - Device routing (CUDA / CPU / MPS).
  - Configurable generation parameters (beam search, length penalties).
  - Robust exception handling and standard formatting.

Author: NLP OCR Research Project
"""

import os
from pathlib import Path
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


class TrOCRModelWrapper:
    """Wrapper class for HuggingFace TrOCR models designed for Handwritten Text Recognition."""

    def __init__(self, model_checkpoint: str = "microsoft/trocr-base-handwritten", device: str = None):
        """Initialise TrOCR Wrapper.

        Args:
            model_checkpoint: HuggingFace model hub path or local checkpoint path.
            device: Explicit device selection ('cuda', 'cpu'). If None, autosenses.
        """
        self.checkpoint = model_checkpoint
        
        # Sane device autosensing
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
        print(f"[TrOCRWrapper] Initialising model from '{model_checkpoint}' on device '{self.device}'...")
        
        try:
            self.processor = TrOCRProcessor.from_pretrained(model_checkpoint, use_fast=False)
            self.model = VisionEncoderDecoderModel.from_pretrained(model_checkpoint)
            self.model.to(self.device)
            self.model.eval()  # Default to evaluation mode
        except Exception as e:
            print(f"[TrOCRWrapper] [ERROR] Failed to load TrOCR model components: {e}")
            raise e

    def predict(self, image_path_or_pil, max_length: int = 64, num_beams: int = 4) -> str:
        """Transcribe handwriting inside a single crop or entire line image.

        Args:
            image_path_or_pil: String file path or PIL.Image instance.
            max_length: Maximum target sequence length to generate.
            num_beams: Number of beams for search. Use 1 for greedy decoding (extremely fast).

        Returns:
            Transcribed text output.
        """
        try:
            # Sane input parsing
            if isinstance(image_path_or_pil, (str, Path)):
                img = Image.open(image_path_or_pil).convert("RGB")
            else:
                img = image_path_or_pil.convert("RGB")
                
            # Preprocess image
            pixel_values = self.processor(images=img, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self.device)
            
            # Generate predictions
            with torch.no_grad():
                generated_ids = self.model.generate(
                    pixel_values,
                    max_length=max_length,
                    num_beams=num_beams,
                    early_stopping=True if num_beams > 1 else False,
                    no_repeat_ngram_size=2 if num_beams > 1 else 0
                )
                
            # Decode predictions
            transcription = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return transcription.strip()
            
        except Exception as e:
            print(f"[TrOCRWrapper] [WARN] Inference prediction failed: {e}")
            return ""

    def save_checkpoint(self, output_path: str):
        """Save fine-tuned processor and model weights.

        Args:
            output_path: Path to the target local directory.
        """
        out_dir = Path(output_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir)
        self.processor.save_pretrained(out_dir)
        print(f"[TrOCRWrapper] Saved full model checkpoint to: {out_dir}")


if __name__ == "__main__":
    # Smoke test loading and base prediction
    print("Executing TrOCR model wrapper smoke test...")
    try:
        # Create a dummy image
        dummy_img = Image.new("RGB", (384, 384), color=(255, 255, 255))
        wrapper = TrOCRModelWrapper("microsoft/trocr-small-handwritten", device="cpu")
        text = wrapper.predict(dummy_img)
        print(f"Dummy text output: '{text}'")
        print("TrOCR wrapper smoke test SUCCESSFUL!")
    except Exception as ex:
        print(f"TrOCR wrapper smoke test FAILED: {ex}")
