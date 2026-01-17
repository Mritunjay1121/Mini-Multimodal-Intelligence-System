import hashlib
import pickle
from pathlib import Path
from typing import Dict, Optional
import json


class CacheManager:

    def __init__(self, cache_dir: str = "./cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        
        # Separate directories for different cache types
        self.features_cache_dir = self.cache_dir / "features"
        self.features_cache_dir.mkdir(exist_ok=True)
        
        print(f"  ✓ Cache manager initialized (cache_dir: {cache_dir})\n")
    
    def _get_image_hash(self, image_path: str) -> str:
        with open(image_path, 'rb') as f:
            image_bytes = f.read()
            return hashlib.md5(image_bytes).hexdigest()
    
    def _get_cache_path(self, cache_type: str, image_hash: str) -> Path:
        return self.features_cache_dir / f"{image_hash}_{cache_type}.pkl"
    
    def get_features(self, image_path: str) -> Optional[Dict]:
       
        try:
            image_hash = self._get_image_hash(image_path)
            cache_path = self._get_cache_path("features", image_hash)
            
            if cache_path.exists():
                with open(cache_path, 'rb') as f:
                    cached_features = pickle.load(f)
                print(f"  ✓ Cache HIT - loaded features from cache (hash: {image_hash[:8]}...)")
                return cached_features
            
            print(f"  ○ Cache MISS - will extract features (hash: {image_hash[:8]}...)")
            return None
            
        except Exception as e:
            print(f"  ⚠ Cache read error: {e}")
            return None
    
    def save_features(self, image_path: str, features: Dict):
        """Save extracted features to cache."""
        try:
            image_hash = self._get_image_hash(image_path)
            cache_path = self._get_cache_path("features", image_hash)
            
            with open(cache_path, 'wb') as f:
                pickle.dump(features, f)
            
            print(f"  ✓ Features cached (hash: {image_hash[:8]}...)\n")
            
        except Exception as e:
            print(f"  ⚠ Cache write error: {e}")
    
    def clear_cache(self):
        """Clear all cached features."""
        import shutil
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(exist_ok=True)
            self.features_cache_dir.mkdir(exist_ok=True)
            print("  ✓ Cache cleared")
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        cache_files = list(self.features_cache_dir.glob("*.pkl"))
        
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            "cached_images": len(cache_files),
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "cache_directory": str(self.cache_dir)
        }
