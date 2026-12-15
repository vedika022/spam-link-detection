
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold
)

from src.split.split import get_domain_groups


pipeline_param_grid = {
    'classifier__C': [1, 10],
    'classifier__class_weight': [None, 'balanced']
}


def tune(pipeline, X_train, y_train):
    groups = get_domain_groups(X_train)

    if groups is None:
        cv = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=42
        )
    else:
        cv = StratifiedGroupKFold(
            n_splits=3,
            shuffle=True,
            random_state=42
        )

    scoring = {
        'accuracy': 'accuracy',
        'precision_macro': 'precision_macro',
        'recall_macro': 'recall_macro',
        'f1_macro': 'f1_macro',
        'f1_weighted': 'f1_weighted'
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=pipeline_param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=2,
        verbose=2,
        refit='f1_macro',
        error_score='raise'
    )

    grid_search.fit(X_train, y_train, groups=groups)

    return grid_search
