# Deep Learning Projects

Two coursework projects in TensorFlow/Keras, run on Google Colab.

## 1. LSTM time-series forecasting (`lstm_forecasting.py`)

Forecasts the next value of a univariate time series from the previous 30 steps.

- **Data:** `art_daily_jumpsup` from the [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB), a periodic daily signal sampled every 5 minutes.
- **Model:** a single LSTM layer (65 units) followed by a Dense output layer, trained with Adam and MSE loss, with early stopping and checkpointing.
- **Split:** first 80% of the windows for training, last 20% for testing; values scaled with MinMaxScaler.
- **Results on the test split (original units):** MAE 3.03, RMSE 5.74 (scaled loss: 0.0019 train, 0.0015 test).

The model follows the daily on/off pattern closely, with a small lag at sudden jumps. This is a forecasting task, not anomaly detection.

![Actual vs predicted](forecast.png)
![Loss curves](loss_curves.png)
![Input data](data_plot.png)

## 2. CIFAR-10 image classification (`cnn_cifar10.py`)

Compares two approaches on CIFAR-10 (10 classes, 32x32 RGB images; 37,500 train / 12,500 validation / 10,000 test):

| Model | Test accuracy |
|---|---|
| CNN from scratch (3 conv blocks with BatchNorm and Dropout, 20 epochs) | 79.67% |
| Xception (ImageNet weights, frozen base, 5 epochs) | 76.25% |

![Comparison of the two models](cifar_comparison.png)

The transfer-learning model was trained for only 5 epochs with a frozen base, so this comparison does not show that one approach is better in general.

![CNN training curves](cifar_scratch_curves.png)

## Running

Open the files in Google Colab (both were written there) and run top to bottom. The LSTM script uses two Colab shell commands (`!git clone`, `!ls`) to download the dataset.

Requirements: `tensorflow`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`.
