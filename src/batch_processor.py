import torch
from PIL import Image
from typing import List, Dict
import numpy as np
from transformers import CLIPProcessor, CLIPModel


class BatchProcessor:

    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", batch_size: int = 32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        
        print(f"  Loading CLIP for batch processing (batch_size: {batch_size})...")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        print(f"  ✓ Batch processor initialized on {self.device}\n")
    
    def extract_batch(self, image_paths: List[str], concepts: List[str]) -> List[Dict]:
       
        print(f"  Processing batch of {len(image_paths)} images...")
        
        # Load all images
        images = [Image.open(path).convert("RGB") for path in image_paths]
        
        # Process in batches
        all_results = []
        
        for i in range(0, len(images), self.batch_size):
            batch_images = images[i:i + self.batch_size]
            batch_paths = image_paths[i:i + self.batch_size]
            
            # Prepare inputs
            inputs = self.processor(
                text=concepts,
                images=batch_images,
                return_tensors="pt",
                padding=True
            ).to(self.device)
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                image_embeds = outputs.image_embeds
                text_embeds = outputs.text_embeds
                
                # Normalize
                image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
                text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
                
                # Compute similarities
                similarities = (image_embeds @ text_embeds.T).cpu().numpy()
            
            # Process each image in batch
            for idx, (sim, path) in enumerate(zip(similarities, batch_paths)):
                probs = np.exp(sim) / np.exp(sim).sum()
                
                professional_score = float(np.mean(probs[:4]))  # First 4 are professional
                amateur_score = float(np.mean(probs[4:]))       # Last 4 are amateur
                
                top_concept_idx = int(np.argmax(probs))
                
                result = {
                    "image_path": path,
                    "professional_score": round(professional_score, 4),
                    "amateur_score": round(amateur_score, 4),
                    "top_concept": concepts[top_concept_idx],
                    "clip_confidence": round(float(np.max(probs)), 4)
                }
                
                all_results.append(result)
        
        print(f"  ✓ Batch processing complete\n")
        return all_results
