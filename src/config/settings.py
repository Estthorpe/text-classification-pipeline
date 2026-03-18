from pathlib import Path

import yaml
from pydantic import field_validator
from pydantic_settings import BaseSettings 
from loguru import logger

class DataConfig(BaseSettings):
    categories: list[str]
    raw_data_path: str
    processed_data_path: str
    train_ratio: float
    val_ratio: float
    test_ratio: float

    @field_validator('train_ratio', 'val_ratio', 'test_ratio')
    @classmethod
    def ratio_must_be_valid(cls, v:float) -> float:
        if not 0.0 < v < 1.0:
            raise ValueError(f"Split ratio must be between 0 and 1, got {v}")
        return v
    
class ModelConfig(BaseSettings):
        pretrained_model_name: str
        max_length: int
        num_labels: int

class TrainingConfig(BaseSettings):
     num_epochs: int
     batch_size: int
     learning_rate: float
     warmup_steps: int
     weight_decay: float
     seed: int

class EvaluationConfig(BaseSettings):
    min_macro_f1: float
    min_baseline_f1: float


class MLflowConfig(BaseSettings):
     experiment_name: str
     tracking_uri: str

class ServingConfig(BaseSettings):
    host: str
    port: int
    model_path: str

class Settings(BaseSettings):
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    mlflow: MLflowConfig
    serving: ServingConfig

    model_config = {"arbitrary_types_allowed": True}


def load_settings(config_path: str = "configs/default.yaml") -> Settings:
    path = Path(config_path)

    if not path.exists():
          raise FileNotFoundError(
               f"Config file not found: {config_path}"
          )
     
    with open(path) as f:
          raw = yaml.safe_load(f)
        
    logger.info(f"Config loaded from {config_path}")

    return Settings(
        data=DataConfig(**raw["data"]),
        model=ModelConfig(**raw["model"]),
        training=TrainingConfig(**raw["training"]),
        evaluation=EvaluationConfig(**raw["evaluation"]),
        mlflow=MLflowConfig(**raw["mlflow"]),
        serving=ServingConfig(**raw["serving"]),
    )


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings

    if _settings is None:
        _settings = load_settings()

    return _settings