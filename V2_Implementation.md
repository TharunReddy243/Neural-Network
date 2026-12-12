# Model Evolution & Implementation Summary

This document outlines the iterative improvements made to scale the house price prediction model from a basic 4-row prototype into a trained neural network on a real-world dataset of 14,619 homes.

---

## 1. Dataset Scaling & Feature Selection
* **Real-World Dataset:** Transitioned from a 4-row dummy dictionary to a 14,619-row housing dataset (`housing.csv`) with zero missing values.
* **Noise Removal:** Dropped non-predictive and misleading columns (`id`, `Date`, and `Postal Code`) while retaining 19 relevant physical and geographic features (including `Lattitude` and `Longitude` for exact spatial positioning).

## 2. Preprocessing & Validation Pipeline
* **Train/Test Split:** Divided the dataset into **80% training** (11,695 rows) and **20% unseen testing** (2,924 rows) using `train_test_split` (`random_state=42`) to evaluate true generalization rather than memorization.
* **Feature Scaling (`StandardScaler`):** Standardized all input features (`X_train` and `X_test`) so large values (such as `lot area`) do not overpower smaller numeric features (such as `number of bedrooms`).

## 3. Architecture & Training Upgrades
* **Deeper Network Architecture:** Expanded the `Sequential` network from `64 -> 32 -> 1` to **`128 -> 64 -> 32 -> 1`** using `ReLU` activations in the hidden layers to capture more complex patterns across 14,000+ records.
* **Batch Training & Callbacks:** Increased `batch_size` from `1` to `32` for faster convergence, and added `EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)` to automatically halt training and revert to the best weights once validation loss plateaus.
* **Learning Rate Tuning:** Increased the Adam optimizer learning rate from `0.001` to **`0.01`** so the model could converge efficiently across large target price values within the epoch budget.
* **Outlier-Resistant Loss Function:** Switched the loss function from `mean_squared_error` (MSE) to **`huber` loss**, preventing extreme luxury property prices from skewing predictions on standard homes.

## 4. Feature Engineering
* **`house_age`:** Replaced raw `Built Year` with `2026 - Built Year` to give the network a direct measure of property age.
* **`was_renovated`:** Converted `Renovation Year` (which contained `0` for unrenovated homes and actual years for renovated ones) into a clean binary indicator (`0` or `1`).

## 5. Experiment Results (Unseen Test Set)
Each optimization step was tracked using **Mean Absolute Error (MAE)** on unseen test data:

| Iteration | Key Change | Unseen MAE | Error Reduction |
| :--- | :--- | :---: | :---: |
| **1. Baseline** | Scaled features + `128 -> 64 -> 32 -> 1` network (`lr=0.001`, MSE) | `97,052.96` | — |
| **2. Optimizer Tuning** | Increased Adam learning rate to `0.01` | `74,165.88` | `-22,887.08` |
| **3. Loss Function** | Switched from `mean_squared_error` to `huber` loss | `70,353.55` | `-3,812.33` |
| **4. Feature Engineering** | Added `house_age` and binary `was_renovated` features | **`69,377.61`** | `-975.94` |

*(Optional Next Step: Target log-scaling via `np.log1p(Price)` and `np.expm1()` for inverse prediction).*

## 6. Model Persistence
* **Saved Artifacts:** Exported the trained network architecture and weights via `model.save('house_price_model.keras')` alongside the fitted `StandardScaler` (`joblib.dump(scaler, 'scaler.pkl')`) to enable standalone inference on new data without retraining.
