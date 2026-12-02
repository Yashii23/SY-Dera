from functools import lru_cache
import logging
from app.config import settings
from app.services.model_service.base import BaseInferenceService
from app.services.model_service.mock_service import MockInferenceService

logger = logging.getLogger("sy_dera.model_factory")


@lru_cache(maxsize=1)
def get_inference_service() -> BaseInferenceService:
    """
    Factory dependency returning the active AI Inference Service instance.

    To switch from the Mock service to a real model:
    1. Implement your model class inheriting from BaseInferenceService.
    2. Add an elif branch below mapping your service type name (e.g. 'production').
    3. Update AI_SERVICE_TYPE in .env.
    """
    service_type = (settings.AI_SERVICE_TYPE or "mock").strip().lower()

    if service_type == "mock":
        logger.info("Initializing MockInferenceService (development mode - results are simulated).")
        return MockInferenceService()

    elif service_type == "production":
        # Real model inference is only permitted through the production gate:
        # validated preprocessing + matching model hash + accepted validation report.
        # Any failure raises ModelGateError (no silent fallback to the mock service).
        # Imports are local so that TensorFlow/Keras are never required in mock mode.
        from app.services.model_service.model_gate import require_production_gate

        decision = require_production_gate(
            manifest_path=settings.MODEL_MANIFEST_PATH,
            report_path=settings.MODEL_VALIDATION_REPORT_PATH,
            model_dir=settings.MODEL_DIR,
        )

        from app.services.model_service.keras_service import KerasInferenceService

        logger.info("Production gate passed. Initializing KerasInferenceService.")
        return KerasInferenceService.from_gate(decision)

    else:
        logger.warning(
            f"Unknown AI_SERVICE_TYPE '{service_type}'. Falling back to MockInferenceService."
        )
        return MockInferenceService()
