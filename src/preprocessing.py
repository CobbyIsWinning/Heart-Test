from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_train_test_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """Split data into train/test sets and scale features with StandardScaler."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
