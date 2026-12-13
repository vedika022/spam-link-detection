from tqdm import tqdm
import joblib
from pathlib import Path

from src.model.baseline_model import get_baseline_models


def train_models(X_train, y_train):

    models = get_baseline_models()
    trained_models = {}

    for name, model in tqdm(
        models.items(),
        desc="Training Models",
        unit="model"
    ):

        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models


def save_models(trained_models):

    path = Path("models/baseline")
    path.mkdir(parents=True, exist_ok=True)

    for name, model in tqdm(
        trained_models.items(),
        desc="Saving Models",
        unit="model"
    ):

        filename = name.lower().replace(" ", "_") + "02" + ".joblib"

        joblib.dump(model, path / filename)