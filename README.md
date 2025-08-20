1. **Abstract:**

 This project develops a deep learning model to forecast gold prices using **Long Short-Term Memory (LSTM)** networks. Historical **gold price data** from **2013 to 2023** is processed and used to train an LSTM model. The workflow includes feature engineering, data normalization, and sequence generation. **Optuna** is employed for hyperparameter tuning, incorporating advanced techniques like dynamic batch sizing and early stopping. The optimized model demonstrates strong predictive performance, achieving a low mean absolute error **(MAE)** on the test set. Results are visualized to highlight prediction accuracy and training dynamics.

2. **Introduction:**

 Gold is a crucial asset in global financial markets, often seen as a hedge against inflation and economic uncertainty. Accurate prediction of gold prices can assist investors and policymakers. Traditional time series models lack the ability to capture complex temporal dependencies, making deep learning—especially LSTM—a compelling alternative.

 This project aims to:
 -	Use LSTM networks to predict future gold prices.
 -	Engineer time-based features from raw historical data.
 -	Apply Optuna for automatic hyperparameter optimization.
 -	Evaluate model performance using multiple metrics.
 -	Interpret the model’s predictions using SHAP to enhance transparency and understand feature contributions.

3. **Methodology:**

 3.1 **Data Description:**

 The dataset is on [Kaggle](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather?select=weather_features.csv) and comprises 2,583 daily records from 2013 to 2023, containing:
 -	Date, Price, Open, High, Low, Volume, Change %

 3.2 **Preprocessing:**

 -	Converted date strings to datetime format and sorted chronologically.
 -	Removed special characters and converted columns to float.
 -	Interpolated missing values in volume.
 -	Added time-based features: day of week, month, year, and weekday/weekend flags.
 -	Normalized using MinMaxScaler.

 3.3 **Sequence Creation:**

 -	Past 60 days used to predict the next 30 days of price.
 -	Training set: 2013–2021 (2,323 entries).
 -	Testing set: 2022 (260 entries).
 -	Resulting shape: X_train (2263, 60, 10), y_train (2263, 30)
 -	Resulting shape: X_test (260, 60, 10), y_test (260, 30)

 3.4 **Baseline Model Architecture Highlights:**

 -	A 4-layer stacked LSTM:
 -	Each with 64 hidden units and tanh activation
 -	Regularized with L2(0.001)
 -	Each layer followed by LayerNormalization and Dropout(0.2)
 -	Two dense layers (64 and 32 units) with relu activation and the same normalization strategy.
 -	Final output layer has 30 units (corresponding to 30-day forecasts).
 -	Final output layer has a linear activation function, since the task is regression.
 -	Loss: Mean Squared Error (MSE), Optimizer: Adam (learning rate = 0.001)
 -	EarlyStopping and ReduceLROnPlateau used.

 3.5 **Baseline LSTM Model (Without Hyperparameter Optimization):**

 Before applying Optuna for hyperparameter optimization, a baseline LSTM model was constructed using fixed architecture and parameters. The training and test datasets were processed into sequential format using the create_sequences() function.
 -	Input shape: X_train shape = (2263, 60, 10), y_train shape = (2263, 30)
 -	Test shape: X_test shape = (200, 60, 10), y_test shape = (200, 30)
 
 Here, the model uses 60 past time steps to predict the next 30 time steps, and each input time step includes 10 features.

 **Why the Number of Sequences Is Slightly Less Than the Dataset Size?**

 When creating input-output sequences for time series forecasting, we use a sliding window approach, where:
 -	past_steps: the number of historical time steps used as input (e.g., 60)
 -	future_steps: the number of future time steps we want to predict (e.g., 30)
In a dataset with N rows, the theoretical number of full sequences is:
N − past_steps − future_steps + 1
However, the improved create_sequences() function allows more flexibility:
 -	It generates full sequences when both input and output windows fit.
 -	If use_all_data=True, it also handles near-end cases by padding the final target sequence using the last available value — increasing the number of usable sequences.
 -	Therefore, the number of sequences is not strictly N - past_steps - future_steps + 1 but can be higher, depending on how much padding occurs.
For instance, in our test set with 260 rows, rather than creating only 171 sequences, the function was able to generate 200 sequences by padding the remaining few at the end. This allows the model to leverage more data, especially near the tail of the series.
Additionally, scaling was handled carefully by:
 -	Fitting the scaler only on the training set to prevent data leakage.
 -	Applying the same transformation to the test set for consistency.
 -	Using separate scalers for features and the target column, allowing accurate inverse transformations for prediction evaluation.

 3.6 **Model Architecture for Hyperparameter Tuning with Optuna**
 -	Objective: Minimize validation loss.
 -	Tuned parameters:
 -	LSTM units: 32–128
 -	Dropout rate: 0.1–0.5
 -	Optimizer: Adam, RMSprop, SGD
 -	Loss function: MSE, MAE, HUBER
 -	Batch size: 32–256 (dynamically increased)
 -	Number of LSTM layers: 1–4
 -	Samplers used: Random, Tree-structured Parzen Estimator (TPE), Gaussian, QMC
4. **Results:**

 4.1 **Initial LSTM Model:**
 -	**Validation Loss** (Test Part): 0.0096
 -	**Validation MAE** (Test Part): 0.0536
 -	Excellent convergence with minimal overfitting, as shown in training curves.
