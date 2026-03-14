# Linear Regression from Scratch

A pure Python implementation of Linear Regression using **Gradient Descent**. 

This project builds the machine learning algorithm entirely from the ground up **without using** `scikit-learn`, focusing on the mathematical underpinnings of optimization, data normalization, and vectorization.

## 🚀 Features

* **Custom Class Structure:** Built using Object-Oriented Programming (OOP).
* **Gradient Descent:** Implements iterative weight optimization.
* **Automatic Normalization (Z-Score):** * Includes a `transform` method to standardize features ($\mu=0, \sigma=1$) to prevent exploding gradients.
* **Intelligent Prediction:** * The `predict` method automatically scales inputs and **un-scales** the output back to original units (e.g., prices, test scores).
* **Custom Evaluation:** Implements **Mean Squared Error (MSE)** and **Root Mean Squared Error (RMSE)** from scratch to evaluate method performance.

## 🛠️ Dependencies

* Python 3.x
* NumPy (for vector math)

```bash
pip install numpy
