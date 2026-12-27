
from verification import verify_prediction

test_predictions = [
    ("Apple___Black_rot", 0.92),
    ("Apple___healthy", 0.05),
    ("Apple___rust", 0.03)
]

result = verify_prediction(test_predictions)

print("\nGREEN GUARD AI VERIFICATION")
print("---------------------------")

for key, value in result.items():
    print(f"{key}: {value}")
