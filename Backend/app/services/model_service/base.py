from abc import ABC, abstractmethod
from typing import Any, Dict
from app.schemas.assessment import AIAnalysisResult


class BaseInferenceService(ABC):
    """
    Abstract interface for AI Inference Services.

    To integrate a real deep-learning / computer-vision model (PyTorch, TensorFlow,
    ONNX, or a cloud model endpoint):
    1. Create a new subclass of BaseInferenceService (e.g., PyTorchInferenceService).
    2. Implement the `analyze_image` method.
    3. Register the class in `app/services/model_service/factory.py`.
    4. Set AI_SERVICE_TYPE=production (or your custom identifier) in the .env file.
    """

    @abstractmethod
    async def analyze_image(
        self,
        image_bytes: bytes,
        metadata: Dict[str, Any],
    ) -> AIAnalysisResult:
        """
        Execute model inference against the image bytes and submission metadata.

        Args:
            image_bytes: Raw binary bytes of the validated uploaded image.
            metadata: Context dictionary containing symptoms, triggers, body site, etc.

        Returns:
            AIAnalysisResult schema containing indicators, severity, confidence, and disclaimers.
        """
        pass
