import pandas as pd
import numpy as np

def load_data(train_path, test_path):
    # Reading test and train data
    df_train=pd.read_csv(train_path)
    df_test=pd.read_csv(test_path)
    return df_train,df_test

def split_df(df_train,seed=42):
    # spliting train data-> 85% train and 15% validation
    df_train = df_train.sample(frac=1, random_state=seed).reset_index(drop=True)
    N=len(df_train)
    split_index=int(0.85*N)
    df_val=df_train.iloc[split_index:,:]
    df_train=df_train.iloc[:split_index,:]
    return df_val,df_train

def set_mean(X):
    return np.mean(X)

def set_standardDeviation(X):
    return np.std(X)

def normalize(X, Mean, Std):
    return (X-Mean)/Std
    