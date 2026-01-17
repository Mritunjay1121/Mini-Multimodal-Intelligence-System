import pytesseract
import easyocr
from PIL import Image
import cv2
import numpy as np
from typing import Dict
from loguru import logger


class OCRExtractor:
    
    def __init__(self, use_easyocr: bool = True):
        self.use_easyocr = use_easyocr
        
        if use_easyocr:
            print("  Loading EasyOCR (English only)...")
            try:
                self.easyocr_reader = easyocr.Reader(['en'], gpu=False)
                logger.info("EasyOCR reader initialized successfully")
                print("  ✓ EasyOCR loaded")
            except Exception as e:
                logger.error(f"Failed to initialize EasyOCR: {str(e)}")
                self.use_easyocr = False
                print("  ✗ EasyOCR failed to load, using Tesseract only")
        
        print("  ✓ Hybrid OCR extractor initialized\n")
    
    def extract_with_tesseract(self, image_path: str) -> Dict:
        try:
            img_cv = cv2.imread(image_path)
            if img_cv is None:
                logger.error(f"Failed to load image with OpenCV: {image_path}")
                raise ValueError(f"Could not read image: {image_path}")
            
            gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            
            logger.debug("Image preprocessed for Tesseract")
        except Exception as e:
            logger.error(f"Image preprocessing failed: {str(e)}")
            return {
                "text": "", 
                "words": [], 
                "avg_confidence": 0.0, 
                "source": "Tesseract",
                "error": str(e)
            }
        
        configs = [
            '--psm 3',
            '--psm 6',
            '--psm 11',
        ]
        
        all_words = []
        all_confidences = []
        
        for config in configs:
            try:
                data = pytesseract.image_to_data(
                    otsu, 
                    output_type=pytesseract.Output.DICT,
                    config=config
                )
                
                for i, conf in enumerate(data['conf']):
                    if int(conf) > 40:
                        word = data['text'][i].strip()
                        if word and len(word) > 0:
                            all_words.append(word)
                            all_confidences.append(int(conf))
            except Exception as e:
                logger.warning(f"Tesseract config {config} failed: {str(e)}")
                continue
        
        try:
            text = pytesseract.image_to_string(otsu)
        except Exception as e:
            logger.error(f"Tesseract text extraction failed: {str(e)}")
            text = ""
        
        unique_words = list(dict.fromkeys(all_words))
        avg_conf = float(np.mean(all_confidences)) if all_confidences else 0.0
        
        logger.debug(f"Tesseract extracted {len(unique_words)} words, avg conf: {avg_conf:.1f}")
        
        return {
            "text": text.strip(),
            "words": unique_words,
            "avg_confidence": avg_conf,
            "source": "Tesseract"
        }
    
    def extract_with_easyocr(self, image_path: str) -> Dict:
        if not self.use_easyocr:
            logger.warning("EasyOCR not available")
            return {
                "text": "", 
                "words": [], 
                "avg_confidence": 0.0, 
                "source": "EasyOCR",
                "error": "EasyOCR not initialized"
            }
        
        try:
            results = self.easyocr_reader.readtext(image_path)
            
            all_text = " ".join([text for (bbox, text, conf) in results])
            words = [text.strip() for (bbox, text, conf) in results if text.strip()]
            confidences = [conf * 100 for (bbox, text, conf) in results]
            avg_conf = float(np.mean(confidences)) if confidences else 0.0
            
            logger.debug(f"EasyOCR extracted {len(words)} words, avg conf: {avg_conf:.1f}")
            
            return {
                "text": all_text,
                "words": words,
                "avg_confidence": avg_conf,
                "source": "EasyOCR"
            }
        except Exception as e:
            logger.error(f"EasyOCR extraction failed: {str(e)}")
            return {
                "text": "", 
                "words": [], 
                "avg_confidence": 0.0, 
                "source": "EasyOCR",
                "error": str(e)
            }
    
    def extract(self, image_path: str) -> Dict:
        print(f"Extracting OCR features from: {image_path}")
        logger.info(f"Starting OCR extraction for {image_path}")
        
        print("  Trying Tesseract OCR...")
        tesseract_result = self.extract_with_tesseract(image_path)
        
        easyocr_result = {"words": [], "text": "", "avg_confidence": 0.0}
        
        if self.use_easyocr:
            if (len(tesseract_result["words"]) < 3 or 
                tesseract_result["avg_confidence"] < 60 or
                not tesseract_result["text"]):
                
                print("  Tesseract results weak, trying EasyOCR...")
                logger.info("Falling back to EasyOCR due to weak Tesseract results")
                easyocr_result = self.extract_with_easyocr(image_path)
        
        try:
            if easyocr_result["avg_confidence"] > tesseract_result["avg_confidence"]:
                best_result = easyocr_result
                print(f"  ✓ Using EasyOCR (confidence: {best_result['avg_confidence']:.1f}%)")
                logger.info(f"Selected EasyOCR (conf: {best_result['avg_confidence']:.1f}%)")
            else:
                best_result = tesseract_result
                print(f"  ✓ Using Tesseract (confidence: {best_result['avg_confidence']:.1f}%)")
                logger.info(f"Selected Tesseract (conf: {best_result['avg_confidence']:.1f}%)")
        except Exception as e:
            logger.error(f"Result comparison failed: {str(e)}")
            best_result = tesseract_result
        
        try:
            all_words = list(set(tesseract_result["words"] + easyocr_result["words"]))
            combined_text = best_result["text"]
            
            if not combined_text and all_words:
                combined_text = " ".join(all_words)
            
            has_text = len(combined_text) > 0 or len(all_words) > 0
            has_price_info = any(
                char in combined_text 
                for char in ['$', '€', '£', '₹', '¥', 'price', 'Price']
            )
            has_brand_text = len([w for w in all_words if len(w) > 3]) > 0
            
            logger.debug(f"Text analysis: has_text={has_text}, has_price={has_price_info}, has_brand={has_brand_text}")
        except Exception as e:
            logger.error(f"Text analysis failed: {str(e)}")
            all_words = []
            combined_text = ""
            has_text = False
            has_price_info = False
            has_brand_text = False
        
        signals = {
            "text_detected": combined_text if has_text else None,
            "words": all_words[:15],
            "word_count": len(all_words),
            "has_text": has_text,
            "has_price_info": has_price_info,
            "has_brand_text": has_brand_text,
            "avg_confidence": round(best_result.get("avg_confidence", 0.0), 2),
            "signal_source": f"Hybrid_OCR_{best_result['source']}",
            "ocr_methods_used": {
                "tesseract_words_found": len(tesseract_result.get("words", [])),
                "easyocr_words_found": len(easyocr_result.get("words", [])),
                "primary_method": best_result['source']
            }
        }
        
        print(f"  Found {len(all_words)} unique words")
        print("✓ OCR extraction complete\n")
        logger.info(f"OCR extraction complete: {len(all_words)} words, method={best_result['source']}")
        
        return signals
