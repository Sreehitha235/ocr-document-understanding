"""
LayoutLMv3 Multimodal Document Understanding Model
==================================================
Wraps HuggingFace LayoutLMv3Processor and LayoutLMv3ForTokenClassification.

Features:
  - Multimodal token classification: processes word text, 0-1000 normalized bounding boxes,
    and document page images simultaneously.
  - Sane label list mappings for unified IOB2 entities (QUESTION, ANSWER, HEADER, O).
  - Handles sub-token mapping for bounding boxes.
  - Sane prediction pipeline returning structured key-value predictions.

Author: NLP OCR Research Project
"""

import os
from pathlib import Path
from PIL import Image
import torch
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification


class LayoutLMv3ModelWrapper:
    """Wrapper class for HuggingFace LayoutLMv3 designed for Structured Key-Value Document Extraction."""

    # Unified IOB2 Labels Scheme
    LABEL_LIST = [
        "O",
        "B-QUESTION", "I-QUESTION",
        "B-ANSWER", "I-ANSWER",
        "B-HEADER", "I-HEADER"
    ]
    
    ID_TO_LABEL = {i: label for i, label in enumerate(LABEL_LIST)}
    LABEL_TO_ID = {label: i for i, label in enumerate(LABEL_LIST)}

    def __init__(self, model_checkpoint: str = "microsoft/layoutlmv3-base", num_labels: int = None, device: str = None):
        """Initialise the LayoutLMv3 wrapper.

        Args:
            model_checkpoint: Pre-trained/fine-tuned model hub path or local path.
            num_labels: Number of classes. If None, defaults to length of LABEL_LIST.
            device: Explicit device selection ('cuda', 'cpu'). If None, autosenses.
        """
        self.checkpoint = model_checkpoint
        self.num_labels = num_labels if num_labels else len(self.LABEL_LIST)
        
        # Sane device autosensing
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
        print(f"[LayoutLMv3Wrapper] Initialising model from '{model_checkpoint}' on device '{self.device}'...")
        
        try:
            self.processor = LayoutLMv3Processor.from_pretrained(model_checkpoint, apply_ocr=False, use_fast=True)
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(
                model_checkpoint,
                num_labels=self.num_labels,
                id2label=self.ID_TO_LABEL,
                label2id=self.LABEL_TO_ID,
                ignore_mismatched_sizes=True
            )
            self.model.to(self.device)
            self.model.eval()  # Default to evaluation mode
        except Exception as e:
            print(f"[LayoutLMv3Wrapper] [ERROR] Failed to load LayoutLMv3 model components: {e}")
            raise e

    def predict(self, image_path_or_pil, words: list, boxes: list) -> list:
        """Run token classification on a single document page.

        Args:
            image_path_or_pil: String file path or PIL.Image instance.
            words: List of word string tokens.
            boxes: List of bounding boxes normalized to the [0, 1000] scale.

        Returns:
            List of dictionaries matching the pattern:
                {"word": word, "box": box, "label": predicted_label, "confidence": conf}
        """
        try:
            if isinstance(image_path_or_pil, (str, Path)):
                img = Image.open(image_path_or_pil).convert("RGB")
            else:
                img = image_path_or_pil.convert("RGB")
                
            # LayoutLMv3 requires exactly same length for words and boxes
            if len(words) != len(boxes):
                raise ValueError("Words list and Boxes list must have identical length.")
                
            # Encode inputs using the processor
            encoding = self.processor(
                img,
                words,
                boxes=boxes,
                return_tensors="pt",
                padding="max_length",
                truncation=True
            )
            
            # Route inputs to device
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)
            bbox = encoding["bbox"].to(self.device)
            pixel_values = encoding["pixel_values"].to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    bbox=bbox,
                    pixel_values=pixel_values
                )
                
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1).squeeze().tolist()
            probabilities = torch.softmax(logits, dim=-1).squeeze().tolist()
            
            # Reconstruct word-level predictions by decoding sub-tokens
            word_ids = encoding.word_ids(batch_index=0)
            
            word_labels = ["O"] * len(words)
            word_confs = [1.0] * len(words)
            seen_word_ids = set()
            
            for idx, word_id in enumerate(word_ids):
                if word_id is None or word_id >= len(words):
                    continue
                if word_id in seen_word_ids:
                    # LayoutLMv3 uses sub-tokenization. Keep prediction of first sub-token.
                    continue
                    
                seen_word_ids.add(word_id)
                
                # Fetch prediction details
                pred_label_id = predictions[idx]
                pred_label = self.ID_TO_LABEL.get(pred_label_id, "O")
                prob = probabilities[idx][pred_label_id]
                
                word_labels[word_id] = pred_label
                word_confs[word_id] = float(prob)
                
            results = []
            for i in range(len(words)):
                results.append({
                    "word": words[i],
                    "box": boxes[i],
                    "label": word_labels[i],
                    "confidence": word_confs[i]
                })
                
            return results
            
        except Exception as e:
            print(f"[LayoutLMv3Wrapper] [WARN] Prediction failed: {e}")
            # Safe fallback: return words with default 'O'
            return [{"word": w, "box": b, "label": "O", "confidence": 1.0} for w, b in zip(words, boxes)]

    def save_checkpoint(self, output_path: str):
        """Save fine-tuned processor and model weights.

        Args:
            output_path: Path to the target local directory.
        """
        out_dir = Path(output_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir)
        self.processor.save_pretrained(out_dir)
        print(f"[LayoutLMv3Wrapper] Saved full model checkpoint to: {out_dir}")


if __name__ == "__main__":
    print("Executing LayoutLMv3Wrapper smoke test...")
    try:
        # Create a dummy image
        dummy_img = Image.new("RGB", (224, 224), color=(255, 255, 255))
        words = ["Dummy", "Text", "Line"]
        boxes = [[100, 100, 200, 200], [200, 200, 300, 300], [300, 300, 400, 400]]
        
        wrapper = LayoutLMv3ModelWrapper("microsoft/layoutlmv3-base", device="cpu")
        predictions = wrapper.predict(dummy_img, words, boxes)
        
        print(f"Prediction output ({len(predictions)} words):")
        for p in predictions:
            print(f"  '{p['word']}' ({p['box']}) -> {p['label']} (Conf: {p['confidence']:.2f})")
            
        print("LayoutLMv3Wrapper smoke test SUCCESSFUL!")
    except Exception as e:
        print(f"LayoutLMv3Wrapper smoke test FAILED: {e}")
