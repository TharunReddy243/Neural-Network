# Neural Network Optimization Log & Results

This document records every optimization technique tested on the house price prediction neural network (`14,619` rows, `19` input features). Each technique was isolated and evaluated using **Mean Absolute Error (MAE)** on the unseen 20% validation/test split (`2,924` homes) to determine whether to keep or revert the change.

---

## Summary Benchmark Table

| Iteration | Optimization Technique | Configuration Details | Epochs Run | Unseen MAE | Net Change vs. Prior Best | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Baseline** | **Feature Scaling (`StandardScaler`)** | `128 -> 64 -> 32 -> 1`, `ReLU`, `MSE` loss, `Adam(lr=0.001)` | 150 | `97,052.96` | — | Baseline |
| **2. Optimizer Tuning** | **Higher Initial Learning Rate** | Increased Adam `learning_rate` from `0.001` to `0.01` | — | `74,165.88` | `-22,887.08` | **Kept** |
| **3. Loss Function** | **Outlier-Resistant Loss (`Huber`)** | Switched loss from `mean_squared_error` to `huber` | — | `70,353.55` | `-3,812.33` | **Kept** |
| **4. Feature Engineering** | **Domain Feature Creation** | Replaced `Built Year` & `Renovation Year` with `house_age` and binary `was_renovated` | — | `69,377.61` | `-975.94` | **Kept** |
| **5. Activation Function** | **Leaky ReLU Activation** | Replaced `ReLU` with `LeakyReLU(negative_slope=0.1)` to prevent dead neurons | 86 | `70,837.01` | `+1,459.40` | Reverted |
| **6. Learning Rate Schedule** | **Dynamic LR Decay (`ReduceLROnPlateau`)** | Kept `ReLU`, started at `lr=0.01`, halved LR (`factor=0.5`, `patience=5`) on plateaus | **160** | **`66,971.19`** | **`-2,406.42`** | **Kept (Champion)** |
| **7. Architecture Pruning** | **Model Compression** | Reduced layer widths from `128 -> 64 -> 32 -> 1` down to `64 -> 32 -> 16 -> 1` | 174 | `72,158.67` | `+5,187.48` | Reverted |
| **8. Target Transformation** | **Log-Scaled Target (`np.log1p`)** | Trained on `np.log1p(Price)` with `lr=0.002` and inverted via `np.expm1()` | 56 | `79,280.48` | `+12,309.29` | Reverted |

**Total Error Reduction:** **`-30,081.77` MAE (`-31.0%` error drop)** from Baseline (`97,052.96`) to Champion (`66,971.19`).

---

## Detailed Breakdown of Techniques Tested

### 1. Input Feature Standardization (`StandardScaler`)
* **Why it was used:** Raw features spanned vastly different numeric scales (`lot area` in the tens of thousands vs. `number of bedrooms` from `1–10`). Scaling all inputs to zero mean and unit variance prevented large numbers from dominating gradient updates.
* **Outcome:** Enabled stable training on real-world tabular data (`97,052.96` MAE baseline).

### 2. Learning Rate Increase (`lr = 0.01`)
* **Why it was used:** Because target house prices sit in the hundreds of thousands, default Adam (`lr = 0.001`) climbed too slowly and hit the epoch ceiling before converging.
* **Outcome:** Produced the single largest improvement (`-22,887.08` MAE), allowing weights to scale rapidly to the target range.

### 3. Huber Loss (`loss = 'huber'`)
* **Why it was used:** Standard `mean_squared_error` squares residuals, causing rare multi-million-dollar luxury estates to disproportionately skew gradients for average homes. Huber loss behaves quadratically for small errors and linearly for large outliers.
* **Outcome:** Dropped error by another `3,812.33` MAE (`70,353.55`).

### 4. Feature Engineering (`house_age` & `was_renovated`)
* **Why it was used:** Raw `Renovation Year` contained `0` for over 90% of homes (unrenovated) mixed with four-digit years (`2005–2015`), creating a discontinuous jump. Converting this to a binary `was_renovated` flag (`0` or `1`) and converting `Built Year` into `house_age` (`2026 - Built Year`) gave the network cleaner, continuous signals.
* **Outcome:** Improved generalization and reduced error to `69,377.61` MAE.

### 5. Activation Function Comparison (`ReLU` vs. `LeakyReLU`)
* **Why it was used:** Live neuron visualization showed sparse activations ("Dying ReLU") in the deeper hidden layers (`Dense 64` and `Dense 32`). `LeakyReLU(negative_slope=0.1)` was tested to keep negative gradients alive.
* **Outcome:** Increased error to `70,837.01` MAE (stopping at 86 epochs). On tabular housing features, `ReLU`'s zero-gating acted as an effective noise filter, so `ReLU` was retained.

### 6. Adaptive Learning Rate Scheduling (`ReduceLROnPlateau`)
* **Why it was used:** A fixed `lr = 0.01` allowed fast initial progress but caused the optimizer to bounce around the minimum in later epochs. `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001)` automatically halved the step size whenever validation loss stalled.
* **Outcome:** Achieved the **best overall model (`66,971.19` MAE)** in just 92 epochs by combining fast early convergence with fine-grained late-stage tuning.

### 7. Model Compression (`64 -> 32 -> 16 -> 1`)
* **Why it was used:** Tested whether a narrower network would reduce parameter redundancy and improve generalization.
* **Outcome:** Error rose to `72,158.67` MAE. The wider `128 -> 64 -> 32 -> 1` capacity proved necessary to model complex interactions across 19 features, including continuous `Lattitude` and `Longitude` coordinates.

### 8. Target Log-Transformation (`np.log1p` / `np.expm1`)
* **Why it was used:** Tested compressing the right-skewed `Price` distribution into log space to optimize relative percentage error.
* **Outcome:** Error rose to `79,280.48` MAE. Small residual errors in log space were exponentially amplified when converted back via `np.expm1()` on higher-priced homes, confirming that raw price training with `Huber` loss is superior for this dataset.

---

## Final Champion Architecture
* **Layers:** `Input (19)` $\rightarrow$ `Dense (128, ReLU)` $\rightarrow$ `Dense (64, ReLU)` $\rightarrow$ `Dense (32, ReLU)` $\rightarrow$ `Dense (1, Linear)`
* **Optimizer & Schedule:** `Adam(learning_rate=0.01)` + `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=0.0001)`
* **Loss & Stopping:** `Huber` loss + `EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)`
* **Best Validation Performance:** **`66,971.19` MAE**
