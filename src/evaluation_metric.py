
import numpy as np
from typing import List, Dict
from collections import defaultdict


class EvaluationMetric:
    
   
    def __init__(self):
        print("  ✓ Evaluation metric initialized\n")
    
    def evaluate(self, predictions: List[Dict], ground_truth: List[Dict]) -> Dict:
        tp = fp = tn = fn = 0
        
        for pred, gt in zip(predictions, ground_truth):
            pred_suitable = (pred['final_verdict'] == "Suitable")
            gt_suitable = gt['is_suitable']
            
            if pred_suitable and gt_suitable:
                tp += 1
            elif pred_suitable and not gt_suitable:
                fp += 1
            elif not pred_suitable and gt_suitable:
                fn += 1
            else:
                tn += 1
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / len(predictions)
        
        # Regression metrics (quality score)
        score_errors = [
            abs(pred['image_quality_score'] - gt['quality_score'])
            for pred, gt in zip(predictions, ground_truth)
        ]
        mae = np.mean(score_errors)
        rmse = np.sqrt(np.mean([e**2 for e in score_errors]))
        
        # Calibration metric (ECE)
        ece = self._calculate_ece(predictions, ground_truth)
        
        return {
            "classification_metrics": {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
                "accuracy": round(accuracy, 4)
            },
            "regression_metrics": {
                "mae": round(mae, 4),
                "rmse": round(rmse, 4)
            },
            "calibration_metrics": {
                "expected_calibration_error": round(ece, 4)
            },
            "confusion_matrix": {
                "true_positive": tp,
                "false_positive": fp,
                "true_negative": tn,
                "false_negative": fn
            },
            "sample_size": len(predictions)
        }
    
    def _calculate_ece(self, predictions: List[Dict], ground_truth: List[Dict], 
                       n_bins: int = 10) -> float:
       
        confidences = [pred['confidence'] for pred in predictions]
        correct = [
            (pred['final_verdict'] == "Suitable") == gt['is_suitable']
            for pred, gt in zip(predictions, ground_truth)
        ]
        
        ece = 0.0
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            
            # Find predictions in this confidence bin
            in_bin = [
                (conf >= bin_lower and conf < bin_upper)
                for conf in confidences
            ]
            
            if not any(in_bin):
                continue
            
            # Average confidence in bin
            bin_confidences = [conf for conf, in_b in zip(confidences, in_bin) if in_b]
            avg_confidence = np.mean(bin_confidences)
            
            # Average accuracy in bin
            bin_correct = [corr for corr, in_b in zip(correct, in_bin) if in_b]
            avg_accuracy = np.mean(bin_correct)
            
            # Weighted contribution to ECE
            bin_weight = len(bin_confidences) / len(confidences)
            ece += bin_weight * abs(avg_confidence - avg_accuracy)
        
        return ece
    
    def generate_report(self, metrics: Dict) -> str:
        report = "\n" + "="*80 + "\n"
        report += "EVALUATION REPORT\n"
        report += "="*80 + "\n\n"
        
        report += "Classification Performance:\n"
        report += f"  Accuracy:  {metrics['classification_metrics']['accuracy']:.1%}\n"
        report += f"  Precision: {metrics['classification_metrics']['precision']:.1%}\n"
        report += f"  Recall:    {metrics['classification_metrics']['recall']:.1%}\n"
        report += f"  F1 Score:  {metrics['classification_metrics']['f1_score']:.1%}\n\n"
        
        report += "Regression Performance:\n"
        report += f"  MAE:  {metrics['regression_metrics']['mae']:.3f}\n"
        report += f"  RMSE: {metrics['regression_metrics']['rmse']:.3f}\n\n"
        
        report += "Calibration:\n"
        report += f"  ECE: {metrics['calibration_metrics']['expected_calibration_error']:.3f}\n"
        report += f"  (Lower is better - measures confidence calibration)\n\n"
        
        report += "Confusion Matrix:\n"
        cm = metrics['confusion_matrix']
        report += f"  TP: {cm['true_positive']}  |  FP: {cm['false_positive']}\n"
        report += f"  FN: {cm['false_negative']}  |  TN: {cm['true_negative']}\n\n"
        
        report += f"Sample Size: {metrics['sample_size']}\n"
        report += "="*80 + "\n"
        
        return report




