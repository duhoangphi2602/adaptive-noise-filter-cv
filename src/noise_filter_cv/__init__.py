"""
Adaptive Noise Classification and Filtering Pipeline
Developed for Digital Image Processing Coursework & Research
"""

__version__ = "0.1.0"
__author__ = "Hoàng Phi & Minh Khang"

from noise_filter_cv.classifier.detector import NoiseClassifier, NoiseType
from noise_filter_cv.pipeline import AdaptiveNoiseFilterPipeline, PipelineResult

__all__ = ["AdaptiveNoiseFilterPipeline", "NoiseClassifier", "NoiseType", "PipelineResult"]
