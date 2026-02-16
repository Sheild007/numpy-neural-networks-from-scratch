import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from utils import *
from model import *
from train_evaluate import *


def create_output_dir(task, config_name=None):
    base_dir = Path("results")
    if config_name:
        task_dir = base_dir / f"task{task}" / config_name
    else:
        task_dir = base_dir / f"task{task}" / "default"
    
    task_dir.mkdir(parents=True, exist_ok=True)
    return task_dir


def run_task1_single(args, output_dir):
    
    # Load and prepare data
    df_train, df_test = load_data(
        "data/california_housing_train.csv",
        "data/california_housing_test.csv"
    )
    df_train, df_val = split_df(df_train)
    
    target_col = df_train.columns[-1]
    train_X = df_train.drop(columns=[target_col]).values
    train_Y = df_train[target_col].values.reshape(-1, 1)
    val_X = df_val.drop(columns=[target_col]).values
    val_Y = df_val[target_col].values.reshape(-1, 1)
    test_X = df_test.drop(columns=[target_col]).values
    test_Y = df_test[target_col].values.reshape(-1, 1)
    
    Mean = compute_mean(train_X)
    Std = compute_standard_deviation(train_X)
    
    # Clean test data
    test_X, test_Y = validate_and_clean_data(test_X, test_Y, Mean, Std)
    
    # Normalize
    train_X = normalize(train_X, Mean, Std)
    val_X = normalize(val_X, Mean, Std)
    test_X = normalize(test_X, Mean, Std)
    
    # Add bias
    train_X = add_bias_column(train_X)
    val_X = add_bias_column(val_X)
    test_X = add_bias_column(test_X)
    
    input_size = train_X.shape[1]
    net = LinearRegressionNetwork(input_size, hidden_size=8)
    net.mean = Mean
    net.std = Std
    
    print(f"\nHyperparameters: lr={args.lr}, epochs={args.epochs}, batch_size={args.batch_size}")
    
    # Train
    model, loss_epoch_tr, loss_epoch_val = train(
        net, train_X, train_Y, val_X, val_Y,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        lr=args.lr
    )
    
    # Test
    y_pred, test_loss, test_r2 = test_function(model, test_X, test_Y)
    
    # Save model
    model_path = output_dir / "model.pkl"
    save_model(model, str(model_path))
    
    # Create and save plots
    plot_path = output_dir / "metrics.png"
    plot_task1_results(loss_epoch_tr, loss_epoch_val, test_Y, y_pred, test_r2, str(plot_path))
    
    # Save metrics to file
    metrics_file = output_dir / "metrics.txt"
    with open(metrics_file, 'w') as f:
        f.write(f"Learning Rate: {args.lr}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Batch Size: {args.batch_size}\n")
        f.write(f"\n=== Test Metrics ===\n")
        f.write(f"Test Loss (MSE): {test_loss:.6f}\n")
        f.write(f"R² Score: {test_r2:.6f}\n")
    
    print(f"\nResults saved to {output_dir}")
    print(f"Test Loss: {test_loss:.6f}")
    print(f"R² Score: {test_r2:.6f}")
    
    return {
        'lr': args.lr,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'test_loss': test_loss,
        'test_r2': test_r2,
        'output_dir': str(output_dir)
    }


def run_task2_single(args, output_dir):
    """Run Task 2 with specified hyperparameters."""
    print("=" * 80)
    print("TASK 2: LOGISTIC REGRESSION - TITANIC DATASET")
    print("=" * 80)
    
    # Load and prepare data
    train_X, train_Y, val_X, val_Y, test_X, test_Y = loadDataset(
        dataset_path="data/task2/train.csv",
        train_size=0.7,
        val_size=0.15,
        test_size=0.15,
        batch_size=args.batch_size
    )
    
    input_size = train_X.shape[1]
    net = LogisticRegressionNetwork(input_size)
    
    print(f"\nHyperparameters: lr={args.lr}, epochs={args.epochs}, batch_size={args.batch_size}")
    
    # Train
    model, loss_epoch_tr, loss_epoch_val, acc_epoch_tr, acc_epoch_val = train_logistic(
        net, train_X, train_Y, val_X, val_Y,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        lr=args.lr
    )
    
    # Test
    y_hat = model.feed_forward(test_X)
    y_pred = (y_hat >= 0.5).astype(int)
    loss = model.logistic_loss(test_Y, y_hat)
    accuracy = compute_accuracy(test_Y, y_pred)
    f1 = compute_f1_score(test_Y, y_pred)
    conf_matrix = compute_confusion_matrix(test_Y, y_pred)
    
    # Save model
    model_path = output_dir / "model.pkl"
    save_model(model, str(model_path))
    
    # Create and save plots
    plot_path = output_dir / "metrics.png"
    plot_task2_results(loss_epoch_tr, loss_epoch_val, acc_epoch_tr, acc_epoch_val,
                       test_Y, y_pred, conf_matrix, accuracy, f1, str(plot_path))
    
    # Save metrics to file
    metrics_file = output_dir / "metrics.txt"
    with open(metrics_file, 'w') as f:
        f.write(f"Learning Rate: {args.lr}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Batch Size: {args.batch_size}\n")
        f.write(f"Test Loss: {loss:.6f}\n")
        f.write(f"Test Accuracy: {accuracy:.6f}\n")
        f.write(f"Test F1 Score: {f1:.6f}\n")
        f.write(f"Confusion Matrix:\n{conf_matrix}\n")
    
    print(f"\nResults saved to {output_dir}")
    print(f"Test Loss: {loss:.6f}")
    print(f"Test Accuracy: {accuracy:.6f}")
    print(f"Test F1 Score: {f1:.6f}")
    
    return {
        'lr': args.lr,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'test_loss': float(loss),
        'test_accuracy': float(accuracy),
        'test_f1': float(f1),
        'output_dir': str(output_dir)
    }


def main():
    parser = argparse.ArgumentParser(
        description='Unified script for Tasks 1 and 2 with hyperparameter support',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Examples:\n  python main.py --task 1\n  python main.py --task 2 --lr 0.01 --epochs 150'
    )
    
    parser.add_argument('--task', type=int, required=True, choices=[1, 2],
                       help='Task to run (1=Linear Regression, 2=Logistic Regression)')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (default: 0.01 for Task 1, 0.001 for Task 2)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (default: 200 for Task 1, 150 for Task 2)')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (default: 32 for Task 1, 16 for Task 2)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    
    args = parser.parse_args()
    
    # Set task-specific default values (best configurations from report)
    if args.task == 1:
        # Best config for Linear Regression: lr=0.01, epochs=200, batch_size=32
        if args.lr is None:
            args.lr = 0.01
        if args.epochs is None:
            args.epochs = 200
        if args.batch_size is None:
            args.batch_size = 32
    else:  # task == 2
        # Best config for Logistic Regression: lr=0.001, epochs=150, batch_size=16
        if args.lr is None:
            args.lr = 0.001
        if args.epochs is None:
            args.epochs = 150
        if args.batch_size is None:
            args.batch_size = 16
    
    # Set random seed
    np.random.seed(args.seed)
    
    # Create output directory
    config_name = f"lr{args.lr}_ep{args.epochs}_bs{args.batch_size}"
    output_dir = create_output_dir(args.task, config_name)
    
    # Run appropriate task
    if args.task == 1:
        run_task1_single(args, output_dir)
    else:
        run_task2_single(args, output_dir)


if __name__ == "__main__":
    main()