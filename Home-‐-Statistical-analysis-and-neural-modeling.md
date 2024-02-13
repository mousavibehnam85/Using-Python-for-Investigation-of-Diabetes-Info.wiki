Welcome to the Using-Python-for-Investigation-of-Diabetes-Info wiki!


# Diabetes Health Indicator Dataset
# https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators



import pandas as pd

#Load the first few rows to inspect the file structure
#df = pd.read_csv('diabetes_012_health_indicators_BRFSS2015.csv', delimiter=',', header=0,nrows=253680)  # Adjust delimiter as needed
df = pd.read_table('diabetes_binary_health_indicators_BRFSS2015.csv', delimiter=',', header=0)
print(df.head())
print(df.columns)

<img width="967" alt="Screenshot 2024-02-13 at 10 57 44 AM" src="https://github.com/mousavibehnam85/Using-Python-for-Investigation-of-Diabetes-Info/assets/154640858/6de70f3e-889d-4ca2-b2bc-dd7b05912ce9">

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

#  'df' is your DataFrame after loading the Excel file
#df = pd.read_table('wdbc.data', delimiter=',', header=None)  # Use '\s+' for spaces, and \t for tabular data

#  Separate features and target

X = df.drop(columns=df.columns[[0, 18, 19, 20, 21]])
y = df[df.columns[0]] 


#  Encode the categorical target variable
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

#  Split data into training, validation, and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

#  Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#  Define the neural network model
model = Sequential([
    Dense(16, input_shape=(X_train_scaled.shape[1],), activation='relu'),
    Dense(128, activation='relu'),
    Dense(128, activation='relu'),
    Dense(32, activation='relu'),
    Dense(32, activation='relu'),
    Dense(8, activation='relu'),
    Dense(y_categorical.shape[1], activation='softmax')  # Output layer
])

#  Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#  Train the model
model.fit(X_train_scaled, y_train, validation_split=0.2, epochs=10, batch_size=21)

#  Evaluate the model on the test set
test_loss, test_acc = model.evaluate(X_test_scaled, y_test)
print(f'Test Accuracy: {test_acc}')


<img width="974" alt="Screenshot 2024-02-13 at 10 58 21 AM" src="https://github.com/mousavibehnam85/Using-Python-for-Investigation-of-Diabetes-Info/assets/154640858/8ab34a85-4289-453d-b81b-2845dd72a98c">


import matplotlib.pyplot as plt
import seaborn as sns

#  Example: Histogram of BMI
plt.figure(figsize=(8, 6))
sns.histplot(df['BMI'], bins=60, kde=True)
plt.title('Distribution of BMI')
plt.xlabel('BMI')
plt.ylabel('Frequency')
plt.show()

<img width="960" alt="Screenshot 2024-02-13 at 10 59 15 AM" src="https://github.com/mousavibehnam85/Using-Python-for-Investigation-of-Diabetes-Info/assets/154640858/a2db3e8c-7e16-4a76-9bbc-21203fcf8f39">

#  Example: Calculate the probability of having high blood pressure (HighBP)
prob_high_bp = df['HighBP'].mean()
print('Probability of having high blood pressure:', prob_high_bp)

#  Example: Calculate conditional probabilities
# Probability of having high cholesterol given high blood pressure
prob_high_chol_given_high_bp = df[df['HighBP'] == 1]['HighChol'].mean()
print('Conditional probability of high cholesterol given high blood pressure:', prob_high_chol_given_high_bp)


<img width="958" alt="Screenshot 2024-02-13 at 10 59 54 AM" src="https://github.com/mousavibehnam85/Using-Python-for-Investigation-of-Diabetes-Info/assets/154640858/46ae7e8a-507c-480f-9cc2-718d9776be46">

#  Example: Scatter plot of BMI vs. Age colored by diabetes status
plt.figure(figsize=(10, 8))
sns.scatterplot(x='BMI', y='Age', hue='Diabetes_binary', data=df, palette='coolwarm')
plt.title('Scatter Plot of BMI vs. Age colored by Diabetes Status')
plt.xlabel('BMI')
plt.ylabel('Age')
plt.show()
<img width="835" alt="Screenshot 2024-02-13 at 11 00 39 AM" src="https://github.com/mousavibehnam85/Using-Python-for-Investigation-of-Diabetes-Info/assets/154640858/40865af3-f564-46a5-bebc-d0571c8e768b">



