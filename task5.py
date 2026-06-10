import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score

df = pd.read_csv("heart.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)


X = df.drop("target", axis=1)
y = df["target"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

dt_accuracy = accuracy_score(y_test, y_pred_dt)

print("\nDecision Tree Accuracy:")
print(dt_accuracy)


plt.figure(figsize=(20,10))

plot_tree(
    dt,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True
)

plt.savefig("decision_tree.png")
plt.show()



print("\nOverfitting Analysis")

dt_full = DecisionTreeClassifier(random_state=42)
dt_full.fit(X_train, y_train)

train_acc = dt_full.score(X_train, y_train)
test_acc = dt_full.score(X_test, y_test)

print("Full Tree Train Accuracy:", train_acc)
print("Full Tree Test Accuracy:", test_acc)

# Controlled Depth Tree

dt_depth = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

dt_depth.fit(X_train, y_train)

train_acc_depth = dt_depth.score(X_train, y_train)
test_acc_depth = dt_depth.score(X_test, y_test)

print("\nControlled Tree (max_depth=3)")
print("Train Accuracy:", train_acc_depth)
print("Test Accuracy:", test_acc_depth)



rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Accuracy:")
print(rf_accuracy)



print("\nModel Comparison")
print("Decision Tree Accuracy :", dt_accuracy)
print("Random Forest Accuracy :", rf_accuracy)



print("\nFeature Importance")

importance = rf.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance)

# Plot Feature Importance

plt.figure(figsize=(10,6))

plt.bar(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xticks(rotation=45)
plt.title("Feature Importance")
plt.tight_layout()

plt.savefig("feature_importance.png")
plt.show()



scores = cross_val_score(
    rf,
    X,
    y,
    cv=5
)

print("\nCross Validation Scores:")
print(scores)

print("Average Cross Validation Accuracy:")
print(scores.mean())

plt.savefig("decision_tree.png")
plt.close()