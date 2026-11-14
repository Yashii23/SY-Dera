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
        # Placeholder for teammate's real model implementation
        # Example:
        # from app.services.model_service.pytorch_service import PyTorchInferenceService
        # return PyTorchInferenceService(model_weights_path="models/eczema_model.pth")
        raise NotImplementedError(
            "Production AI model service is not yet registered. "
            "Set AI_SERVICE_TYPE=mock in .env to use the development mock service, "
            "or register your model class in app/services/model_service/factory.py."
        )

    else:
        logger.warning(
            f"Unknown AI_SERVICE_TYPE '{service_type}'. Falling back to MockInferenceService."
        )
        return MockInferenceService()
