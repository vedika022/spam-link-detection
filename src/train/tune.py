from sklearn.model_selection import GridSearchCV, StratifiedKFold


pipeline_param_grid = {
    'classifier__C': [0.01, 0.1, 1, 10, 100],
    'classifier__class_weight': [None, 'balanced']
}


def tune(pipeline, X_train, y_train):
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=pipeline_param_grid,
        scoring='f1_weighted',
        cv=cv,
        n_jobs=-1,
        verbose=2,
        refit=True,
        error_score='raise'
    )

    grid_search.fit(X_train, y_train)

    return grid_search