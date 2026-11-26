
import joblib
import pandas as pd

model = joblib.load("spam_detection.pkl")

print("\n================================")
print("       SMS SPAM DETECTION")
print("================================")

message = input("Enter SMS message: ")

new_data = pd.DataFrame({
    "v2": [message]
})

prediction = model.predict(new_data)[0]

print("\n================================")
print("       PREDICTION RESULT")
print("================================")

if prediction == "spam":
    print("Result: SPAM MESSAGE! PLEASE BEWARE OF THIS FRAUD MESSAGE")
else:
    print("Result: GENUINE MESSAGE....")

print("================================")
