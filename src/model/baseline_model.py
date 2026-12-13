
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_baseline_models():

    models = {

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        ),

        "AdaBoost": AdaBoostClassifier(
            random_state=42
        ),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier())
        ]),

        "SGD": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SGDClassifier(
                loss="log_loss",
                max_iter=1000,
                random_state=42
            ))
        ]),

        "Extra Trees": ExtraTreesClassifier(
            random_state=42,
            n_jobs=-1
        ),

        "Gaussian NB": GaussianNB()

    }

    return models
