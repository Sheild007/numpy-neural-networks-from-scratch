# Deep Learning Assignment 2

## Run

```bash
# Task 1 - Linear Regression (default: lr=0.01, epochs=200, batch_size=32)
python main.py --task 1

# Task 2 - Logistic Regression (default: lr=0.001, epochs=150, batch_size=16)
python main.py --task 2

# Custom hyperparameters
python main.py --task 1 --lr 0.01 --epochs 100 --batch_size 64
```

## Files

- `main.py` - Main script with argparse for running tasks
- `model.py` - Linear and Logistic regression network implementations
- `train_evaluate.py` - Training, testing, and plotting functions
- `dataloader.py` - Dataset and DataLoader classes
- `utils.py` - Data loading, preprocessing, and metric utilities
- `hyperparameter_search.py` - Grid search for hyperparameter tuning
- `normalization_comparison.py` - Compare with/without normalization
- `generate_report.py` - Generate analysis report with plots
