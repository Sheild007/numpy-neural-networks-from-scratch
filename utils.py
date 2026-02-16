import pandas as pd
import numpy as np

# TASK1
def load_data(train_path, test_path):
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    return df_train, df_test

def split_df(df_train, seed=42):
    df_train = df_train.sample(frac=1, random_state=seed).reset_index(drop=True)
    N = len(df_train)
    split_index = int(0.85 * N)
    df_val = df_train.iloc[split_index:, :]
    df_train = df_train.iloc[:split_index, :]
    return df_train, df_val

def compute_mean(X):
    return np.mean(X, axis=0)

def compute_standard_deviation(X):
    return np.std(X, axis=0)

def normalize(X, Mean, Std):
    # Avoid division by zero
    Std = np.where(Std == 0, 1, Std)
    X_norm = (X - Mean) / Std
    return X_norm

def clean_outliers(X, Mean, Std, threshold=3):
    """
    Remove rows with outliers: values beyond threshold * std from mean.
    This helps handle corrupted/extreme values in the test set.
    """
    Z_scores = np.abs((X - Mean) / (Std + 1e-10))
    mask = np.all(Z_scores <= threshold, axis=1)
    return mask

def validate_and_clean_data(X, Y, Mean, Std):
    """
    Validate and clean test data using domain knowledge:
    1. Remove NaN values
    2. Apply reasonable bounds based on California Housing domain
    3. Remove extreme outliers (>3 std from training mean)
    """
    # Ensure Y is 2D
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    
    # Remove NaN rows
    nan_mask = ~(np.isnan(X).any(axis=1) | np.isnan(Y).any(axis=1))
    X_clean = X[nan_mask]
    Y_clean = Y[nan_mask]
    
    # Apply reasonable domain bounds (California Housing Dataset)
    # Features: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
    bounds = [
        (0.5, 20),          # MedInc: median income in $10,000s
        (1, 55),            # HouseAge: years (1-52 typical)
        (1, 20),            # AveRooms: rooms per household
        (0.5, 5),           # AveBedrms: bedrooms per household
        (10, 10000),        # Population: people per block group
        (0.5, 15),          # AveOccup: persons per household
        (32, 42),           # Latitude: California range
        (-125, -114),       # Longitude: California range
    ]
    
    # Create mask for valid values
    valid_mask = np.ones(X_clean.shape[0], dtype=bool)
    for col_idx, (min_val, max_val) in enumerate(bounds):
        col_mask = (X_clean[:, col_idx] >= min_val) & (X_clean[:, col_idx] <= max_val)
        valid_mask &= col_mask
    
    X_clean = X_clean[valid_mask]
    Y_clean = Y_clean[valid_mask]
    
    # Also remove extreme target values (should be in reasonable price range)
    # Target: median house value in $100,000s, typically 0.15-5.00
    target_mask = (Y_clean >= 0.15) & (Y_clean <= 6.0)
    target_mask = target_mask.flatten()
    X_clean = X_clean[target_mask]
    Y_clean = Y_clean[target_mask]
    
    # Ensure Y maintains 2D shape
    if Y_clean.ndim == 1:
        Y_clean = Y_clean.reshape(-1, 1)
    
    return X_clean, Y_clean

def add_bias_column(X):
    """Add bias column (ones) to feature matrix."""
    N = X.shape[0]
    ones = np.ones((N, 1))
    return np.hstack([X, ones])

# TASK2

def preprocess_titanic(df):
    """
    Enhanced Preprocessing: One-Hot Encoding + Family Dynamics + Title Extraction.
    """
    df = df.copy()
    
    # 1. NEW: Title Extraction (The "Secret Sauce")
    if 'Name' in df.columns:
        df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        # Group rare titles into 'Rare'
        df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 
                                         'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
        df['Title'] = df['Title'].replace('Mlle', 'Miss')
        df['Title'] = df['Title'].replace('Ms', 'Miss')
        df['Title'] = df['Title'].replace('Mme', 'Mrs')
        
        # Map titles to numeric values
        title_mapping = {"Mr": 1, "Miss": 2, "Mrs": 3, "Master": 4, "Rare": 5}
        df['Title'] = df['Title'].map(title_mapping).fillna(0)
    
    # 2. Family Dynamics
    if 'SibSp' in df.columns and 'Parch' in df.columns:
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        # Optional: Fare per person (normalizes wealth)
        if 'Fare' in df.columns:
            df['FarePerPerson'] = df['Fare'] / df['FamilySize']

    # 3. Binary Encoding
    if 'Sex' in df.columns:
        df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    
    # 4. One-Hot Encoding for Ports
    if 'Embarked' in df.columns:
        df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
        df = pd.get_dummies(df, columns=['Embarked'], prefix='Port')

    # 5. Clean up
    columns_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    
    # 6. Median Imputation for missing numbers
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64', 'uint8', 'int32']:
            df[col] = df[col].fillna(df[col].median())
    
    # 7. Format for training
    if 'Survived' in df.columns:
        y = df['Survived'].values.reshape(-1, 1)
        X = df.drop(columns=['Survived']).values
    else:
        X = df.values
        y = None
    
    return X.astype(float), y

def data_split(X, Y, train_size=0.7, val_size=0.15, test_size=0.15, seed=42):
    
    np.random.seed(seed)
    N = X.shape[0]
    indices = np.random.permutation(N)
    
    train_end = int(train_size * N)
    val_end = train_end + int(val_size * N)
    
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]
    
    train_X = X[train_indices]
    train_Y = Y[train_indices]
    val_X = X[val_indices]
    val_Y = Y[val_indices]
    test_X = X[test_indices]
    test_Y = Y[test_indices]
    
    return train_X, train_Y, val_X, val_Y, test_X, test_Y

def loadDataset(dataset_path, train_size=0.7, val_size=0.15, test_size=0.15, batch_size=32):
    # Load dataset
    df = pd.read_csv(dataset_path)
    
    # Preprocess data
    X, Y = preprocess_titanic(df)
    
    # Split into train/val/test
    train_X, train_Y, val_X, val_Y, test_X, test_Y = data_split(
        X, Y, train_size, val_size, test_size
    )
    
    # Compute mean and std from training data only
    mean = compute_mean(train_X)
    std = compute_standard_deviation(train_X)
    
    # Normalize all sets using training statistics
    train_X = normalize(train_X, mean, std)
    val_X = normalize(val_X, mean, std)
    test_X = normalize(test_X, mean, std)
    
    return train_X, train_Y, val_X, val_Y, test_X, test_Y

