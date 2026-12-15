import numpy as np
from sklearn.model_selection import (
    StratifiedGroupKFold,
    train_test_split
)


def get_domain_groups(X):
    if not hasattr(X, 'columns') or 'domain' not in X.columns:
        return None

    groups = X['domain']
    if 'url' in X.columns:
        groups = groups.fillna(X['url'])

    groups = groups.fillna('').astype(str)
    return groups if groups.nunique() >= 7 else None


def _select_rows(values, indices):
    return values.iloc[indices] if hasattr(values, 'iloc') else values[indices]


def split_data(X, y, random_state=42):
    groups = get_domain_groups(X)
    if groups is not None:
        splitter = StratifiedGroupKFold(
            n_splits=7,
            shuffle=True,
            random_state=random_state
        )
        folds = list(splitter.split(X, y, groups))
        test_indices = folds[0][1]
        val_indices = folds[1][1]
        train_indices = np.concatenate(
            [fold[1] for fold in folds[2:]]
        )

        return (
            _select_rows(X, train_indices),
            _select_rows(X, val_indices),
            _select_rows(X, test_indices),
            _select_rows(y, train_indices),
            _select_rows(y, val_indices),
            _select_rows(y, test_indices)
        )

    # First split: 70% train, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=random_state,
        stratify=y
    )

    # Second split: 15% validation, 15% testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=y_temp
    )

    # print("Dataset splitting completed!")
    # print("-----------------------------")
    # print(f"Training samples:   {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    # print(f"Validation samples: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
    # print(f"Testing samples:    {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test