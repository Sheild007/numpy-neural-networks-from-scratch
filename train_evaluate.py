import pickle
import numpy as np
from dataloader import DataSet, get_data_loader
import matplotlib.pyplot as plt


def train(net, train_X, train_Y, val_X, val_Y, batch_size, n_epochs, lr):
   
    loss_epoch_tr = []
    loss_epoch_val = []

    # Create DataLoaders
    train_dataset = DataSet(train_X, train_Y)
    val_dataset = DataSet(val_X, val_Y)
    train_loader = get_data_loader(train_dataset, batch_size)
    val_loader = get_data_loader(val_dataset, batch_size, shuffle=False)

    for epoch in range(n_epochs):
        # Training phase: Batch-wise training
        batch_losses_tr = []
        for X_b, y_b in train_loader:
            # Convert to numpy arrays
            X_b = X_b.numpy()
            y_b = y_b.numpy().reshape(-1, 1)
            
            # 1. Feed Forward
            y_hat = net.feed_forward(X_b)
            
            # 2. Compute Loss
            loss = net.l2_loss(y_b, y_hat)
            batch_losses_tr.append(loss)
            
            # 3. Compute Gradient
            grad = net.compute_gradient(X_b, y_b, y_hat)
            
            # 4. Optimization (Update Parameters)
            net.optimization(lr, grad)

        avg_train_loss = np.mean(batch_losses_tr)
        loss_epoch_tr.append(avg_train_loss)
        
        # Validation phase: Batch-wise validation
        batch_losses_val = []
        for X_b, y_b in val_loader:
            X_b = X_b.numpy()
            y_b = y_b.numpy().reshape(-1, 1)
            
            y_hat = net.feed_forward(X_b)
            loss = net.l2_loss(y_b, y_hat)
            batch_losses_val.append(loss)
        
        avg_val_loss = np.mean(batch_losses_val)
        loss_epoch_val.append(avg_val_loss)

        print(f"Epoch {epoch+1}/{n_epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    return [net, loss_epoch_tr, loss_epoch_val]

def test_function(train_model, test_X, test_Y):
 
    # 1. Forward pass to get predictions
  
    y_pred = train_model.feed_forward(test_X)
    
    # 2. Compute Loss
    loss = train_model.l2_loss(test_Y, y_pred)
    
    # 3. Compute R2 Score
    r2 = compute_r2_score(test_Y, y_pred)
    
    print(f"Test Loss: {loss:.4f}")
    print(f"Test R2 Score: {r2:.4f}")
    
    return y_pred, loss, r2

def train_logistic(net, train_X, train_Y, val_X, val_Y, batch_size, n_epochs, lr):
    
    loss_epoch_tr = []
    loss_epoch_val = []
    acc_epoch_tr = []
    acc_epoch_val = []

    # Create DataLoaders
    train_dataset = DataSet(train_X, train_Y)
    val_dataset = DataSet(val_X, val_Y)
    train_loader = get_data_loader(train_dataset, batch_size)
    val_loader = get_data_loader(val_dataset, batch_size, shuffle=False)

    for epoch in range(n_epochs):
        # Training phase
        batch_losses_tr = []
        all_train_preds = []
        all_train_labels = []
        
        for X_b, y_b in train_loader:
            X_b = X_b.numpy()
            y_b = y_b.numpy().reshape(-1, 1)
            
            # 1. Feed Forward
            y_hat = net.feed_forward(X_b)
            
            # 2. Compute Loss
            loss = net.logistic_loss(y_b, y_hat)
            batch_losses_tr.append(loss)
            
            # 3. Compute Gradient
            grad_theta, grad_bias = net.compute_gradient(X_b, y_b, y_hat)
            
            # 4. Optimization (Update Parameters)
            net.optimization(grad_theta, grad_bias, lr)
            
            # Store predictions for accuracy
            all_train_preds.append((y_hat >= 0.5).astype(int))
            all_train_labels.append(y_b)

        avg_train_loss = np.mean(batch_losses_tr)
        loss_epoch_tr.append(avg_train_loss)
        
        # Calculate training accuracy
        train_preds = np.vstack(all_train_preds)
        train_labels = np.vstack(all_train_labels)
        train_acc = np.mean(train_preds == train_labels)
        acc_epoch_tr.append(train_acc)
        
        # Validation phase
        batch_losses_val = []
        all_val_preds = []
        all_val_labels = []
        
        for X_b, y_b in val_loader:
            X_b = X_b.numpy()
            y_b = y_b.numpy().reshape(-1, 1)
            
            y_hat = net.feed_forward(X_b)
            loss = net.logistic_loss(y_b, y_hat)
            batch_losses_val.append(loss)
            
            all_val_preds.append((y_hat >= 0.5).astype(int))
            all_val_labels.append(y_b)
        
        avg_val_loss = np.mean(batch_losses_val)
        loss_epoch_val.append(avg_val_loss)
        
        # Calculate validation accuracy
        val_preds = np.vstack(all_val_preds)
        val_labels = np.vstack(all_val_labels)
        val_acc = np.mean(val_preds == val_labels)
        acc_epoch_val.append(val_acc)

        print(f"Epoch {epoch+1}/{n_epochs}, Train Loss: {avg_train_loss:.4f}, "
              f"Val Loss: {avg_val_loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

    return [net, loss_epoch_tr, loss_epoch_val, acc_epoch_tr, acc_epoch_val]

def test_function_logistic(train_model, test_X, test_Y):
  
    # 1. Forward pass to get predictions
    y_hat = train_model.feed_forward(test_X)
    y_pred = (y_hat >= 0.5).astype(int)
    
    # 2. Compute Loss
    loss = train_model.logistic_loss(test_Y, y_hat)
    
    # 3. Compute Metrics
    accuracy = compute_accuracy(test_Y, y_pred)
    f1 = compute_f1_score(test_Y, y_pred)
    conf_matrix = compute_confusion_matrix(test_Y, y_pred)
    
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test F1 Score: {f1:.4f}")
    print(f"Confusion Matrix:\n{conf_matrix}")
    
    return y_pred, loss, accuracy, f1, conf_matrix

def save_model(model, filename='model.pkl'):
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {filename}")

def load_model(filename='model.pkl'):

    with open(filename, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded from {filename}")
    return model

def compute_r2_score(y_true, y_pred):
  
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    mean_y_true = np.mean(y_true)
    
    # Sum of Squared Residuals
    ss_res = np.sum((y_true - y_pred) ** 2)
    
    # Total Sum of Squares
    ss_tot = np.sum((y_true - mean_y_true) ** 2)
    
    if ss_tot == 0:
        return 0.0
        
    r2 = 1 - (ss_res / ss_tot)
    return r2

def compute_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

def binary_confusion(y_true,y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))
    return tp,tn,fp,fn

def compute_f1_score(y_true, y_pred):

    tp,_,fp,fn=binary_confusion(y_true,y_pred)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return f1

def compute_confusion_matrix(y_true, y_pred):
    tp,tn,fp,fn=binary_confusion(y_true,y_pred)
    return np.array([[tn, fp], [fn, tp]])


def plot_metrics(train_losses, val_losses, y_true, y_pred, title="Linear Regression"):
  
    plt.figure(figsize=(15, 5))

    # Plot 1: Loss Curve
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('L2 Loss')
    plt.title(f'{title}: Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    # Plot 2: Prediction vs Ground Truth
    plt.subplot(1, 3, 2)
    plt.scatter(y_true, y_pred, alpha=0.5, color='blue', label='Predictions')
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal Fit')
    plt.xlabel('Ground Truth')
    plt.ylabel('Predictions')
    plt.title('Prediction vs Ground Truth')
    plt.legend()
    plt.grid(True)
    
    # Plot 3: R^2 Score Evolution (if available)
    plt.subplot(1, 3, 3)
    r2 = compute_r2_score(y_true, y_pred)
    plt.bar(['R² Score'], [r2], color='green')
    plt.ylabel('R² Score')
    plt.title(f'R² Score = {r2:.4f}')
    plt.ylim([0, 1])
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}_metrics.png')
    plt.show()

def plot_logistic_metrics(train_losses, val_losses, train_accs, val_accs, y_true, y_pred, confusion_matrix, title="Logistic Regression"):
   
    plt.figure(figsize=(18, 10))

    # Plot 1: Loss Curve
    plt.subplot(2, 3, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Cross-Entropy Loss')
    plt.title(f'{title}: Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    # Plot 2: Accuracy Curve
    plt.subplot(2, 3, 2)
    plt.plot(train_accs, label='Training Accuracy')
    plt.plot(val_accs, label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title(f'{title}: Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)

    # Plot 3: Confusion Matrix
    plt.subplot(2, 3, 3)
    plt.imshow(confusion_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Negative', 'Positive'])
    plt.yticks(tick_marks, ['Negative', 'Positive'])
    
    # Add text annotations
    thresh = confusion_matrix.max() / 2.
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(confusion_matrix[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if confusion_matrix[i, j] > thresh else "black")
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    # Plot 4: Metrics Bar Chart
    plt.subplot(2, 3, 4)
    accuracy = compute_accuracy(y_true, y_pred)
    f1 = compute_f1_score(y_true, y_pred)
    metrics = ['Accuracy', 'F1 Score']
    values = [accuracy, f1]
    plt.bar(metrics, values, color=['green', 'orange'])
    plt.ylabel('Score')
    plt.title('Test Set Metrics')
    plt.ylim([0, 1])
    plt.grid(True, axis='y')

    # Plot 5: Class Distribution
    plt.subplot(2, 3, 5)
    unique, counts = np.unique(y_true, return_counts=True)
    plt.bar(['Class 0', 'Class 1'], counts, color=['red', 'blue'])
    plt.ylabel('Count')
    plt.title('Class Distribution')
    plt.grid(True, axis='y')

    # Plot 6: Prediction Distribution
    plt.subplot(2, 3, 6)
    unique_pred, counts_pred = np.unique(y_pred, return_counts=True)
    plt.bar(['Pred 0', 'Pred 1'], counts_pred, color=['orange', 'cyan'])
    plt.ylabel('Count')
    plt.title('Prediction Distribution')
    plt.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}_metrics.png')
    plt.show()


def plot_task1_results(loss_epoch_tr, loss_epoch_val, test_Y, y_pred, test_r2, save_path):
    
    plt.figure(figsize=(12, 4))
    
    # Plot 1: Loss Curve
    plt.subplot(1, 3, 1)
    plt.plot(loss_epoch_tr, label='Training Loss')
    plt.plot(loss_epoch_val, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('L2 Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot 2: Prediction vs Ground Truth
    plt.subplot(1, 3, 2)
    plt.scatter(test_Y, y_pred, alpha=0.5, color='blue', label='Predictions')
    min_val = min(np.min(test_Y), np.min(y_pred))
    max_val = max(np.max(test_Y), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal Fit')
    plt.xlabel('Ground Truth')
    plt.ylabel('Predictions')
    plt.title('Prediction vs Ground Truth')
    plt.legend()
    plt.grid(True)
    
    # Plot 3: R² Score
    plt.subplot(1, 3, 3)
    plt.bar(['R² Score'], [test_r2], color='green', width=0.5)
    plt.ylabel('Score')
    plt.title(f'R² = {test_r2:.4f}')
    plt.ylim([0, max(1, test_r2 * 1.1)])
    plt.grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plots saved to {save_path}")


def plot_task2_results(loss_epoch_tr, loss_epoch_val, acc_epoch_tr, acc_epoch_val,
                       test_Y, y_pred, conf_matrix, accuracy, f1, save_path):
    
    plt.figure(figsize=(18, 10))
    
    # Plot 1: Loss Curve
    plt.subplot(2, 3, 1)
    plt.plot(loss_epoch_tr, label='Training Loss')
    plt.plot(loss_epoch_val, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Cross-Entropy Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot 2: Accuracy Curve
    plt.subplot(2, 3, 2)
    plt.plot(acc_epoch_tr, label='Training Accuracy')
    plt.plot(acc_epoch_val, label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)
    
    # Plot 3: Confusion Matrix
    plt.subplot(2, 3, 3)
    plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Negative', 'Positive'])
    plt.yticks(tick_marks, ['Negative', 'Positive'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Add text annotations
    thresh = conf_matrix.max() / 2.
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(conf_matrix[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if conf_matrix[i, j] > thresh else "black")
    
    # Plot 4: Metrics Bar Chart
    plt.subplot(2, 3, 4)
    metrics = ['Accuracy', 'F1 Score']
    values = [accuracy, f1]
    plt.bar(metrics, values, color=['green', 'orange'])
    plt.ylabel('Score')
    plt.title('Test Set Metrics')
    plt.ylim([0, 1])
    plt.grid(True, axis='y')
    
    # Plot 5: Class Distribution
    plt.subplot(2, 3, 5)
    unique, counts = np.unique(test_Y, return_counts=True)
    plt.bar(['Class 0', 'Class 1'], counts, color=['red', 'blue'])
    plt.ylabel('Count')
    plt.title('Class Distribution')
    plt.grid(True, axis='y')
    
    # Plot 6: Prediction Distribution
    plt.subplot(2, 3, 6)
    unique_pred, counts_pred = np.unique(y_pred, return_counts=True)
    plt.bar(['Pred 0', 'Pred 1'], counts_pred, color=['orange', 'cyan'])
    plt.ylabel('Count')
    plt.title('Prediction Distribution')
    plt.grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plots saved to {save_path}")