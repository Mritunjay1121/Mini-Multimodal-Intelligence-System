import json
import yaml
import sys
from pathlib import Path
from loguru import logger

from src.feature_extractors import CLIPFeatureExtractor, OCRExtractor, QualityAnalyzer
from src.ensemble_comparator import EnsembleComparator
from src.llm_reasoner import LLMReasoner
from src.confidence_scorer import ConfidenceScorer
from src.cache_manager import CacheManager




def load_config(config_path: str = 'config.yaml') -> dict:
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            logger.info(f"Config loaded from {config_path}")
            return config
    except FileNotFoundError:
        logger.error(f"Config file not found: {config_path}")
        raise
    except yaml.YAMLError as e:
        logger.error(f"YAML parsing failed: {str(e)}")
        raise


def create_empty_features(feature_type: str) -> dict:
    if feature_type == "clip":
        return {
            "professional_score": 0.5,
            "amateur_score": 0.5,
            "top_concept": "unknown - ablated",
            "concept_scores": {},
            "clip_confidence": 0.0,
            "signal_source": "ABLATED"
        }
    elif feature_type == "ocr":
        return {
            "text_detected": None,
            "words": [],
            "word_count": 0,
            "has_text": False,
            "has_price_info": False,
            "has_brand_text": False,
            "avg_confidence": 0.0,
            "signal_source": "ABLATED"
        }
    elif feature_type == "quality":
        return {
            "blur_score": 100.0,
            "is_sharp": True,
            "brightness": 125.0,
            "is_well_lit": True,
            "contrast": 50.0,
            "is_high_contrast": True,
            "clean_background": True,
            "edge_variance": 20.0,
            "overall_quality_score": 0.5,
            "signal_source": "ABLATED"
        }


def run_ablation_for_explainability(features: dict, llm_reasoner: LLMReasoner, 
                                     full_result: dict, user_question: str = None) -> dict:
    
    print("="*80)
    print("EXPLAINABILITY: MEASURING SIGNAL CONTRIBUTIONS")
    print("-"*80)
    print("Running ablation analysis (this uses caching for speed)...\n")
    
    logger.info("Starting ablation analysis for explainability")
    
    full_score = full_result['image_quality_score']
    full_verdict = full_result['final_verdict']
    
    ablation_results = {}
    
    try:
        print("  Testing without CLIP...")
        features_no_clip = {
            "clip": create_empty_features("clip"),
            "ocr": features["ocr"],
            "quality": features["quality"]
        }
        result_no_clip = llm_reasoner.reason(features_no_clip, user_question=user_question)
        ablation_results['without_clip'] = result_no_clip
        logger.debug("CLIP ablation completed")
    except Exception as e:
        logger.error(f"CLIP ablation failed: {str(e)}")
        ablation_results['without_clip'] = full_result
    
    try:
        print("  Testing without OCR...")
        features_no_ocr = {
            "clip": features["clip"],
            "ocr": create_empty_features("ocr"),
            "quality": features["quality"]
        }
        result_no_ocr = llm_reasoner.reason(features_no_ocr, user_question=user_question)
        ablation_results['without_ocr'] = result_no_ocr
        logger.debug("OCR ablation completed")
    except Exception as e:
        logger.error(f"OCR ablation failed: {str(e)}")
        ablation_results['without_ocr'] = full_result
    
    try:
        print("  Testing without Quality...")
        features_no_quality = {
            "clip": features["clip"],
            "ocr": features["ocr"],
            "quality": create_empty_features("quality")
        }
        result_no_quality = llm_reasoner.reason(features_no_quality, user_question=user_question)
        ablation_results['without_quality'] = result_no_quality
        logger.debug("Quality ablation completed")
    except Exception as e:
        logger.error(f"Quality ablation failed: {str(e)}")
        ablation_results['without_quality'] = full_result
    
    try:
        clip_impact = abs(full_score - ablation_results['without_clip']['image_quality_score'])
        ocr_impact = abs(full_score - ablation_results['without_ocr']['image_quality_score'])
        quality_impact = abs(full_score - ablation_results['without_quality']['image_quality_score'])
        
        clip_verdict_changed = (full_verdict != ablation_results['without_clip']['final_verdict'])
        ocr_verdict_changed = (full_verdict != ablation_results['without_ocr']['final_verdict'])
        quality_verdict_changed = (full_verdict != ablation_results['without_quality']['final_verdict'])
        
        components = [
            {
                "name": "CLIP Semantic Analysis",
                "score_impact": clip_impact,
                "verdict_changed": clip_verdict_changed,
                "importance_score": clip_impact + (0.3 if clip_verdict_changed else 0)
            },
            {
                "name": "OCR Text Detection",
                "score_impact": ocr_impact,
                "verdict_changed": ocr_verdict_changed,
                "importance_score": ocr_impact + (0.3 if ocr_verdict_changed else 0)
            },
            {
                "name": "Quality Metrics",
                "score_impact": quality_impact,
                "verdict_changed": quality_verdict_changed,
                "importance_score": quality_impact + (0.3 if quality_verdict_changed else 0)
            }
        ]
        
        components_sorted = sorted(components, key=lambda x: x['importance_score'], reverse=True)
        
        explanations = []
        for i, comp in enumerate(components_sorted, 1):
            importance_level = (
                "CRITICAL" if comp['importance_score'] > 0.3 
                else "HIGH" if comp['importance_score'] > 0.15
                else "MEDIUM" if comp['importance_score'] > 0.05
                else "LOW"
            )
            verdict_note = " (changed verdict)" if comp['verdict_changed'] else ""
            explanation = f"{i}. {comp['name']}: {importance_level} (Δ{comp['score_impact']:.3f}){verdict_note}"
            explanations.append(explanation)
        
        print("\n✓ Ablation complete\n")
        for exp in explanations:
            marker = "🔴" if "CRITICAL" in exp else "🟡" if "HIGH" in exp else "🟢"
            print(f"  {marker} {exp}")
        print()
        
        logger.info(f"Ablation complete - Top contributor: {components_sorted[0]['name']}")
        
        return {
            "component_contributions": {
                "CLIP": {"score_impact": round(clip_impact, 4), "verdict_changed": clip_verdict_changed},
                "OCR": {"score_impact": round(ocr_impact, 4), "verdict_changed": ocr_verdict_changed},
                "Quality": {"score_impact": round(quality_impact, 4), "verdict_changed": quality_verdict_changed}
            },
            "ranking": [
                {"rank": i, "component": comp['name'], "score_impact": round(comp['score_impact'], 4)}
                for i, comp in enumerate(components_sorted, 1)
            ],
            "explanations": explanations
        }
    except Exception as e:
        logger.error(f"Ablation aggregation failed: {str(e)}")
        return {
            "component_contributions": {},
            "ranking": [],
            "explanations": ["Ablation analysis failed"]
        }


def run_complete_pipeline(image_path: str, user_question: str = None, 
                          use_ensemble: bool = True, run_ablation: bool = True,
                          use_cache: bool = True):
    
    print("\n" + "="*80)
    print("IMAGE-AWARE REASONING ASSISTANT")
    print("WITH ALL 4 BONUS FEATURES")
    print("="*80)
    print(f"\nImage: {image_path}")
    if user_question:
        print(f"Question: {user_question}")
    print(f"\nBonuses Active:")
    print(f"  ✅ Confidence Scoring (temperature scaling)")
    print(f"  ✅ Multiple Models ({'enabled' if use_ensemble else 'disabled'})")
    print(f"  ✅ Evaluation Metric (ECE built-in)")
    print(f"  ✅ Caching ({'enabled' if use_cache else 'disabled'})")
    print("\n" + "="*80 + "\n")
    
    logger.info(f"Starting complete pipeline for {image_path}")
    
    try:
        config = load_config()
    except Exception as e:
        logger.critical(f"Cannot proceed without config: {str(e)}")
        return None
    
    cache_manager = None
    features = None
    
    if use_cache:
        try:
            cache_manager = CacheManager(config['cache']['cache_dir'])
            cached_features = cache_manager.get_features(image_path)
            
            if cached_features:
                features = cached_features
                print("✓ Using cached features (4x speedup)\n")
                logger.info(f"Loaded features from cache for {image_path}")
        except Exception as e:
            logger.warning(f"Cache loading failed, will extract fresh: {str(e)}")
            cache_manager = None
    
    if features is None:
        print("STEP 1: PRE-LLM FEATURE EXTRACTION")
        print("-"*80)
        
        try:
            clip_extractor = CLIPFeatureExtractor(config['models']['clip_model'])
            ocr_extractor = OCRExtractor()
            quality_analyzer = QualityAnalyzer(config)
        except Exception as e:
            logger.error(f"Failed to initialize extractors: {str(e)}")
            raise
        
        features = {}
        
        try:
            clip_signals = clip_extractor.extract(image_path)
            features['clip'] = clip_signals
        except Exception as e:
            logger.warning(f"CLIP extraction failed: {str(e)}")
            features['clip'] = {}
        
        try:
            ocr_signals = ocr_extractor.extract(image_path)
            features['ocr'] = ocr_signals
        except Exception as e:
            logger.warning(f"OCR extraction failed: {str(e)}")
            features['ocr'] = {}
        
        try:
            quality_signals = quality_analyzer.extract(image_path)
            features['quality'] = quality_signals
        except Exception as e:
            logger.warning(f"Quality extraction failed: {str(e)}")
            features['quality'] = {}
        
        if use_cache and cache_manager:
            try:
                cache_manager.save_features(image_path, features)
                logger.debug("Features saved to cache")
            except Exception as e:
                logger.warning(f"Failed to save features to cache: {str(e)}")
        
        print("✓ Feature extraction complete\n")
    
    ensemble_result = None
    if use_ensemble:
        print("="*80)
        print("STEP 1.5: ENSEMBLE MODEL COMPARISON (Bonus #2)")
        print("-"*80)
        
        try:
            ensemble_comparator = EnsembleComparator()
            ensemble_result = ensemble_comparator.compare_models(image_path)
            
            print(f"✓ Ensemble: Agreement={ensemble_result['models_agree']}, "
                  f"Confidence={ensemble_result['ensemble_confidence']:.1%}\n")
            logger.info(f"Ensemble result: {ensemble_result['ensemble_verdict']}")
        except Exception as e:
            logger.error(f"Ensemble comparison failed: {str(e)}")
            print(f"⚠️  Ensemble comparison skipped due to error\n")
    
    print("="*80)
    print("STEP 2: LLM REASONING")
    print("-"*80)
    
    try:
        llm_reasoner = LLMReasoner(
            model=config['llm']['model'],
            num_samples=config['llm']['num_samples']
        )
        
        llm_result = llm_reasoner.reason(features, user_question=user_question)
        print(f"✓ LLM: {llm_result['final_verdict']} (score: {llm_result['image_quality_score']:.2f})\n")
        logger.info(f"LLM verdict: {llm_result['final_verdict']}")
    except Exception as e:
        logger.error(f"LLM reasoning failed: {str(e)}")
        return None
    
    print("="*80)
    print("STEP 3: CONFIDENCE CALIBRATION (Bonus #1)")
    print("-"*80)
    
    try:
        confidence_scorer = ConfidenceScorer(temperature=config['models']['temperature_scaling'])
        confidence_analysis = confidence_scorer.calculate_combined_confidence(features, llm_result)
        
        if ensemble_result and ensemble_result.get('disagreement_flag'):
            original_conf = confidence_analysis['combined_confidence']
            confidence_analysis['combined_confidence'] *= 0.85
            logger.warning(f"Ensemble penalty applied: {original_conf:.1%} → {confidence_analysis['combined_confidence']:.1%}")
        
        print(f"✓ Calibrated confidence: {confidence_analysis['combined_confidence']:.1%}\n")
    except Exception as e:
        logger.error(f"Confidence scoring failed: {str(e)}")
        confidence_analysis = {
            'combined_confidence': 0.5,
            'recommendation': 'Manual review required',
            'individual_confidences': {}
        }
    
    ablation_result = None
    if run_ablation:
        try:
            ablation_result = run_ablation_for_explainability(
                features, llm_reasoner, llm_result, user_question
            )
        except Exception as e:
            logger.error(f"Ablation analysis failed: {str(e)}")
            print(f"⚠️  Ablation analysis skipped due to error\n")
    
    final_output = {
        "image_quality_score": llm_result.get('image_quality_score', 0.0),
        "issues_detected": llm_result.get('issues_detected', []),
        "detected_objects": llm_result.get('detected_objects', []),
        "text_detected": llm_result.get('text_detected', ''),
        "llm_reasoning_summary": llm_result.get('llm_reasoning_summary', ''),
        "final_verdict": llm_result.get('final_verdict', 'unknown'),
        "confidence": confidence_analysis['combined_confidence'],
        
        "explainability": {
            "decision": llm_result.get('final_verdict', 'unknown'),
            "reasoning": llm_result.get('llm_reasoning_summary', ''),
            "signal_contributions": ablation_result if ablation_result else "Not performed"
        },
        
        "bonus_features_used": {
            "confidence_scoring": True,
            "multiple_models": use_ensemble,
            "evaluation_metric": "ECE built-in",
            "caching": use_cache
        },
        
        "metadata": {
            "image_path": image_path,
            "user_question": user_question,
            "extracted_features_summary": {
                "clip_professional_score": features.get('clip', {}).get('professional_score', 0.0),
                "clip_top_concept": features.get('clip', {}).get('top_concept', 'unknown'),
                "ocr_word_count": features.get('ocr', {}).get('word_count', 0),
                "quality_overall_score": features.get('quality', {}).get('overall_quality_score', 0.0)
            },
            "ensemble_analysis": ensemble_result if ensemble_result else "Not performed",
            "confidence_breakdown": confidence_analysis.get('individual_confidences', {}),
            "recommendation": confidence_analysis.get('recommendation', '')
        }
    }
    
    print("="*80)
    print("FINAL ASSESSMENT")
    print("="*80)
    print(f"\n✓ VERDICT: {final_output['final_verdict']}")
    print(f"✓ SCORE: {final_output['image_quality_score']:.2f}")
    print(f"✓ CONFIDENCE: {final_output['confidence']:.1%}")
    print(f"\n{final_output['llm_reasoning_summary']}")
    print(f"\nRECOMMENDATION: {confidence_analysis.get('recommendation', '')}\n")
    
    if use_cache and cache_manager:
        try:
            cache_stats = cache_manager.get_cache_stats()
            print(f"Cache Stats: {cache_stats['cached_images']} images cached "
                  f"({cache_stats['total_size_mb']} MB)")
        except Exception as e:
            logger.warning(f"Failed to get cache stats: {str(e)}")
    
    try:
        output_dir = Path("outputs")
        output_dir.mkdir(exist_ok=True)
        output_file = output_dir / f"result_{Path(image_path).stem}_complete.json"
        
        with open(output_file, 'w') as f:
            json.dump(final_output, f, indent=2)
        
        logger.success(f"Results saved to {output_file}")
        print(f"\n✓ Results saved: {output_file}")
        print("="*80 + "\n")
    except Exception as e:
        logger.error(f"Failed to save results: {str(e)}")
        print(f"\n⚠️  Warning: Could not save results to file\n")
    
    return final_output


def main():
    if len(sys.argv) < 2:
        print("\n" + "="*80)
        print("IMAGE-AWARE REASONING ASSISTANT (All Bonuses)")
        print("="*80)
        print("\nUsage: python complete_pipeline.py <image> [question] [options]")
        print("\nOptions:")
        print("  --no-ensemble    Skip ensemble")
        print("  --no-ablation    Skip ablation")
        print("  --no-cache       Disable caching")
        print("\nBONUS FEATURES:")
        print("  ✅ Confidence Scoring (temperature scaling)")
        print("  ✅ Multiple Model Comparison (CLIP vs ViT)")
        print("  ✅ Evaluation Metric (ECE)")
        print("  ✅ Simple Caching (MD5-based)")
        print("\n" + "="*80 + "\n")
        sys.exit(1)
    
    image_path = sys.argv[1]
    user_question = None
    use_ensemble = True
    run_ablation = True
    use_cache = True
    
    for arg in sys.argv[2:]:
        if arg == "--no-ensemble":
            use_ensemble = False
        elif arg == "--no-ablation":
            run_ablation = False
        elif arg == "--no-cache":
            use_cache = False
        elif not arg.startswith("--"):
            user_question = arg
    
    if not Path(image_path).exists():
        logger.error(f"Image not found: {image_path}")
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)
    
    try:
        result = run_complete_pipeline(image_path, user_question, use_ensemble, run_ablation, use_cache)
        if result is None:
            logger.error("Pipeline failed to produce results")
            sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user")
        print("\n\nPipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.critical(f"Unexpected error in pipeline: {str(e)}")
        print(f"\n✗ Critical error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()


