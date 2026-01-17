import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import Dict
import numpy as np


class CLIPFeatureExtractor:


    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        print(f"  ✓ CLIPFeatureExtractor initialized on {self.device}")

    def extract(self, image_path: str) -> Dict:
        
        image = Image.open(image_path).convert("RGB")

        # EXACT SAME CONCEPTS as ensemble comparator
        concepts = [
            # Professional (indices 0-3)
            "professional high quality product photo",
            "clean white background studio photo", 
            "professional product photography",
            "high quality e-commerce photo",
            # Amateur (indices 4-7)
            "amateur casual smartphone photo",
            "poor lighting home photo",
            "low quality blurry image",
            "unprofessional cluttered background"
        ]

        inputs = self.processor(text=concepts, images=image, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]

        # Professional score: average of first 4 professional concepts
        professional_probs = probs[:4]
        professional_score = float(np.mean(professional_probs))

        # Amateur score: average of last 4 amateur concepts  
        amateur_probs = probs[4:]
        amateur_score = float(np.mean(amateur_probs))

        # Top concept
        top_concept_idx = int(np.argmax(probs))
        top_concept = concepts[top_concept_idx]
        top_prob = float(probs[top_concept_idx])

        # All concept scores for debugging
        concept_scores = {
            concepts[i]: float(probs[i]) for i in range(len(concepts))
        }

        result = {
            "professional_score": round(professional_score, 4),
            "amateur_score": round(amateur_score, 4),
            "top_concept": top_concept,
            "top_concept_prob": round(top_prob, 4),
            "clip_confidence": round(float(np.max(probs)), 4),
            "concept_scores": concept_scores,
            "all_probs": {concepts[i]: float(probs[i]) for i in range(len(concepts))},
        }

        print(f"  ✓ CLIP: prof={result['professional_score']:.3f}, "
              f"amat={result['amateur_score']:.3f}, top={top_concept}")

        return result
