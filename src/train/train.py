from tqdm import tqdm
import joblib
from pathlib import Path
from model.baseline_model import model_name

from src.model.baseline_model import get_baseline_model
from src.train.tune import tune



def train_model(X_train, y_train):

    pipeline = get_baseline_model()

    model = tune(pipeline ,X_train, y_train)
    print("Best Parameters:")
    print(model.best_params_)

    print("\nBest CV Score:")
    print(model.best_score_)

    best_model = model.best_estimator_

    return best_model


def save_model(model):

    path = Path("models/baseline")
    path.mkdir(parents=True, exist_ok=True)

    for model_file in path.glob("*.joblib"):
        model_file.unlink()

    
    filename = model_name.lower().replace(" ", "_") + "_with_CV"+".joblib"
    joblib.dump(model, path / filename)
    