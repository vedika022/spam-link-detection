from sklearn.model_selection import train_test_split


def split_data(X, y, random_state=42):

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