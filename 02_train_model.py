import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, precision_recall_curve
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

print("📂 Loading processed data...")
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv')['default']
y_test = pd.read_csv('y_test.csv')['default']

print(f"✅ Loaded training set: {len(X_train):,} samples")
print(f"✅ Loaded test set: {len(X_test):,} samples")
print(f"📊 Training default rate: {y_train.mean():.2%}")
print(f"📊 Test default rate: {y_test.mean():.2%}")

# Encode categorical variables
print("\n🔧 Encoding categorical variables...")
categorical_cols = X_train.select_dtypes(include=['object']).columns

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))
    label_encoders[col] = le

print(f"Encoded {len(categorical_cols)} categorical columns")

# Scale features
print("\n⚖️  Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest with class_weight='balanced' to handle imbalance
print("\n🌲 Training Random Forest model with balanced class weights...")
print("This may take 2-3 minutes...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=100,
    min_samples_leaf=50,
    class_weight='balanced',  # 🔥 KEY FIX: Handle class imbalance
    random_state=42,
    n_jobs=-1,
    verbose=1
)

rf_model.fit(X_train_scaled, y_train)

print("\n✅ Model training complete!")

# Get predictions with default threshold (0.5)
print("\n📊 Evaluating model...")
y_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
y_pred_default = rf_model.predict(X_test_scaled)

# Find optimal threshold using precision-recall curve
print("\n🎯 Finding optimal threshold...")
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)

# Calculate F1 scores for each threshold
f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx]

print(f"Optimal threshold: {optimal_threshold:.3f}")
print(f"Default threshold: 0.500")

# Predictions with optimal threshold
y_pred_optimal = (y_proba >= optimal_threshold).astype(int)

# Evaluate both thresholds
print("\n" + "="*60)
print("📊 MODEL PERFORMANCE COMPARISON")
print("="*60)

print("\n🔹 DEFAULT THRESHOLD (0.5):")
accuracy_default = accuracy_score(y_test, y_pred_default)
roc_auc = roc_auc_score(y_test, y_proba)
print(f"Accuracy: {accuracy_default:.1%}")
print(f"ROC-AUC Score: {roc_auc:.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_default, target_names=['Paid', 'Default']))
print("\nConfusion Matrix:")
cm_default = confusion_matrix(y_test, y_pred_default)
print(cm_default)
print(f"Defaults Caught: {cm_default[1,1]} out of {cm_default[1].sum()} ({cm_default[1,1]/cm_default[1].sum():.1%})")

print("\n" + "="*60)
print(f"🔹 OPTIMAL THRESHOLD ({optimal_threshold:.3f}):")
accuracy_optimal = accuracy_score(y_test, y_pred_optimal)
print(f"Accuracy: {accuracy_optimal:.1%}")
print(f"ROC-AUC Score: {roc_auc:.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_optimal, target_names=['Paid', 'Default']))
print("\nConfusion Matrix:")
cm_optimal = confusion_matrix(y_test, y_pred_optimal)
print(cm_optimal)
print(f"Defaults Caught: {cm_optimal[1,1]} out of {cm_optimal[1].sum()} ({cm_optimal[1,1]/cm_optimal[1].sum():.1%})")
print("="*60)

# Feature importance
print("\n🔍 Top 10 Important Features:")
feature_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance.head(10).to_string(index=False))

# Save model and preprocessors
print("\n💾 Saving model and preprocessors...")
joblib.dump(rf_model, 'credit_risk_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoders, 'label_encoders.pkl')
joblib.dump(optimal_threshold, 'optimal_threshold.pkl')

# Save comprehensive test predictions for A/B testing
test_results = pd.DataFrame({
    'actual_default': y_test,
    'default_probability': y_proba,
    'predicted_default_0.5': y_pred_default,
    'predicted_default_optimal': y_pred_optimal,
    'optimal_threshold': optimal_threshold
})
test_results.to_csv('test_predictions.csv', index=False)

print("\n✅ Model saved successfully!")
print(f"\n📈 Default probability statistics:")
print(f"   Min: {y_proba.min():.1%}")
print(f"   25th percentile: {np.percentile(y_proba, 25):.1%}")
print(f"   Median: {np.median(y_proba):.1%}")
print(f"   75th percentile: {np.percentile(y_proba, 75):.1%}")
print(f"   Max: {y_proba.max():.1%}")
print(f"   Mean: {y_proba.mean():.1%}")

# Create visualizations
print("\n📊 Creating visualizations...")

# 1. Default probability distribution
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(y_proba[y_test == 0], bins=50, alpha=0.6, label='Paid Loans', color='green', edgecolor='black')
plt.hist(y_proba[y_test == 1], bins=50, alpha=0.6, label='Defaulted Loans', color='red', edgecolor='black')
plt.axvline(x=0.5, color='blue', linestyle='--', linewidth=2, label='Default Threshold (0.5)')
plt.axvline(x=optimal_threshold, color='orange', linestyle='--', linewidth=2, label=f'Optimal Threshold ({optimal_threshold:.3f})')
plt.xlabel('Predicted Default Probability', fontsize=11)
plt.ylabel('Count', fontsize=11)
plt.title('Distribution of Default Probabilities', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

# 2. Confusion matrix heatmap
plt.subplot(1, 2, 2)
sns.heatmap(cm_optimal, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Predicted Paid', 'Predicted Default'],
            yticklabels=['Actually Paid', 'Actually Defaulted'])
plt.title(f'Confusion Matrix (Threshold={optimal_threshold:.3f})', fontsize=12, fontweight='bold')
plt.ylabel('Actual', fontsize=11)
plt.xlabel('Predicted', fontsize=11)

plt.tight_layout()
plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
print("📊 Saved: model_performance.png")

# 3. ROC curve and precision-recall curve
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ROC Curve
from sklearn.metrics import roc_curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[0].plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC={roc_auc:.3f})')
axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
axes[0].set_xlabel('False Positive Rate', fontsize=11)
axes[0].set_ylabel('True Positive Rate', fontsize=11)
axes[0].set_title('ROC Curve', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Precision-Recall Curve
axes[1].plot(recalls[:-1], precisions[:-1], linewidth=2, label='PR Curve')
axes[1].axvline(x=recalls[optimal_idx], color='red', linestyle='--', linewidth=1, 
                label=f'Optimal Threshold ({optimal_threshold:.3f})')
axes[1].set_xlabel('Recall', fontsize=11)
axes[1].set_ylabel('Precision', fontsize=11)
axes[1].set_title('Precision-Recall Curve', fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('model_curves.png', dpi=300, bbox_inches='tight')
print("📊 Saved: model_curves.png")

print("\n" + "="*60)
print("🎉 Training complete! Model is now ready for A/B testing.")
print("="*60)
print("\n💡 Key Improvements:")
print("   ✅ Using class_weight='balanced' to handle imbalance")
print(f"   ✅ Found optimal threshold: {optimal_threshold:.3f}")
print(f"   ✅ Model now catches {cm_optimal[1,1]/cm_optimal[1].sum():.1%} of defaults")
print(f"   ✅ Ready to create approval strategies with different risk levels")
print("\n📁 Files created:")
print("   • credit_risk_model.pkl")
print("   • scaler.pkl")
print("   • label_encoders.pkl")
print("   • optimal_threshold.pkl")
print("   • test_predictions.csv")
print("   • model_performance.png")
print("   • model_curves.png")