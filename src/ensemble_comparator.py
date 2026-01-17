

from transformers import (
    CLIPModel, CLIPProcessor, 
    ViTImageProcessor, ViTForImageClassification
)
import torch
from PIL import Image
import numpy as np
from typing import Dict
from loguru import logger


class EnsembleComparator:
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Initializing ensemble comparator on {self.device}")
        
        print("  Loading ensemble models...")
        
        try:
            self.clip_model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32"
            ).to(self.device)
            self.clip_processor = CLIPProcessor.from_pretrained(
                "openai/clip-vit-base-patch32"
            )
            logger.debug("CLIP model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {str(e)}")
            raise
        
        try:
            self.vit_processor = ViTImageProcessor.from_pretrained(
                'google/vit-base-patch16-224'
            )
            self.vit_model = ViTForImageClassification.from_pretrained(
                'google/vit-base-patch16-224'
            ).to(self.device)
            logger.debug("ViT model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load ViT model: {str(e)}")
            raise
        
        print("  ✓ Ensemble models loaded (CLIP + ViT)\n")
    
    def get_clip_assessment(self, image_path: str) -> Dict:
        try:
            image = Image.open(image_path).convert("RGB")
            logger.debug(f"Processing image with CLIP: {image_path}")
        except Exception as e:
            logger.error(f"Failed to load image for CLIP: {str(e)}")
            raise
        
        concepts = [
            "professional high quality product photo",
            "amateur low quality casual photo"
        ]
        
        try:
            inputs = self.clip_processor(
                text=concepts, 
                images=image, 
                return_tensors="pt", 
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.clip_model(**inputs)
                logits = outputs.logits_per_image
                probs = logits.softmax(dim=-1).cpu().numpy()[0]
            
            professional_prob = float(probs[0])
            verdict = "professional" if professional_prob > 0.5 else "amateur"
            
            logger.debug(f"CLIP assessment: {verdict} (prob: {professional_prob:.3f})")
            
            return {
                "model": "CLIP",
                "professional_prob": round(professional_prob, 4),
                "amateur_prob": round(1 - professional_prob, 4),
                "verdict": verdict,
                "confidence": round(float(max(probs)), 4)
            }
        except Exception as e:
            logger.error(f"CLIP inference failed: {str(e)}")
            return {
                "model": "CLIP",
                "professional_prob": 0.5,
                "amateur_prob": 0.5,
                "verdict": "unknown",
                "confidence": 0.0
            }
    
    def get_vit_assessment(self, image_path: str) -> Dict:
        try:
            image = Image.open(image_path).convert("RGB")
            logger.debug(f"Processing image with ViT: {image_path}")
        except Exception as e:
            logger.error(f"Failed to load image for ViT: {str(e)}")
            raise
        
        try:
            inputs = self.vit_processor(images=image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.vit_model(**inputs)
                probs = outputs.logits.softmax(dim=-1)
                top_prob = float(probs.max())
                top_class_idx = int(probs.argmax())
            
            is_professional = top_prob > 0.3
            verdict = "professional" if is_professional else "amateur"
            
            logger.debug(f"ViT assessment: {verdict} (top_prob: {top_prob:.3f}, class: {top_class_idx})")
            
            return {
                "model": "ViT",
                "professional_prob": round(top_prob if is_professional else 1 - top_prob, 4),
                "amateur_prob": round(1 - top_prob if is_professional else top_prob, 4),
                "verdict": verdict,
                "confidence": round(top_prob, 4),
                "top_class_id": top_class_idx
            }
        except Exception as e:
            logger.error(f"ViT inference failed: {str(e)}")
            return {
                "model": "ViT",
                "professional_prob": 0.5,
                "amateur_prob": 0.5,
                "verdict": "unknown",
                "confidence": 0.0,
                "top_class_id": -1
            }
    
    def compare_models(self, image_path: str) -> Dict:
        print(f"  Running ensemble comparison on: {image_path}")
        logger.info(f"Starting ensemble comparison for {image_path}")
        
        try:
            clip_result = self.get_clip_assessment(image_path)
        except Exception as e:
            logger.error(f"CLIP assessment failed: {str(e)}")
            clip_result = {
                "model": "CLIP",
                "professional_prob": 0.5,
                "amateur_prob": 0.5,
                "verdict": "unknown",
                "confidence": 0.0
            }
        
        try:
            vit_result = self.get_vit_assessment(image_path)
        except Exception as e:
            logger.error(f"ViT assessment failed: {str(e)}")
            vit_result = {
                "model": "ViT",
                "professional_prob": 0.5,
                "amateur_prob": 0.5,
                "verdict": "unknown",
                "confidence": 0.0,
                "top_class_id": -1
            }
        
        try:
            models_agree = clip_result['verdict'] == vit_result['verdict']
            
            votes = [clip_result['verdict'], vit_result['verdict']]
            verdict_counts = {v: votes.count(v) for v in set(votes)}
            ensemble_verdict = max(verdict_counts, key=verdict_counts.get)
            
            avg_confidence = np.mean([
                clip_result['confidence'], 
                vit_result['confidence']
            ])
            
            if not models_agree:
                avg_confidence *= 0.6
                logger.warning(f"Model disagreement detected: CLIP={clip_result['verdict']}, ViT={vit_result['verdict']}")
            
            ensemble_prof_prob = np.mean([
                clip_result['professional_prob'],
                vit_result['professional_prob']
            ])
            
            print(f"  ✓ Ensemble: CLIP={clip_result['verdict']}, ViT={vit_result['verdict']}, Agreement={models_agree}\n")
            logger.info(f"Ensemble result: {ensemble_verdict} (confidence: {avg_confidence:.3f})")
            
            return {
                "clip_assessment": clip_result,
                "vit_assessment": vit_result,
                "models_agree": models_agree,
                "ensemble_verdict": ensemble_verdict,
                "ensemble_professional_prob": round(ensemble_prof_prob, 4),
                "ensemble_confidence": round(avg_confidence, 4),
                "disagreement_flag": not models_agree,
                "explanation": (
                    "Models agree - high reliability" if models_agree 
                    else "⚠️ Models disagree - uncertainty detected, manual review recommended"
                ),
                "vote_distribution": verdict_counts
            }
        except Exception as e:
            logger.error(f"Ensemble aggregation failed: {str(e)}")
            return {
                "clip_assessment": clip_result,
                "vit_assessment": vit_result,
                "models_agree": False,
                "ensemble_verdict": "unknown",
                "ensemble_professional_prob": 0.5,
                "ensemble_confidence": 0.0,
                "disagreement_flag": True,
                "explanation": "Ensemble comparison failed - manual review required",
                "vote_distribution": {}
            }
