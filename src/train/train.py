from tqdm import tqdm
import joblib
from pathlib import Path
from sklearn.metrics import f1_score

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


def save_models(trained_models, X_val, y_val):

    path = Path("models/baseline")
    path.mkdir(parents=True, exist_ok=True)

    scored_models = []
    for name, model in trained_models.items():
        score = f1_score(
            y_val,
            model.predict(X_val),
            average="weighted",
            zero_division=0
        )
        scored_models.append((score, name, model))

    selected_models = [
        (score, name, model)
        for score, name, model in sorted(
            scored_models,
            key=lambda item: item[0],
            reverse=True
        )
        if score >= 0.90
    ][:3]

    for model_file in path.glob("*.joblib"):
        model_file.unlink()

    for score, name, model in tqdm(
        selected_models,
        desc="Saving Models",
        unit="model"
    ):
        filename = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(model, path / filename)
        print(f"Saved {name} (validation weighted F1: {score:.3f})")