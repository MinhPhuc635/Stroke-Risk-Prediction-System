# ============================================================
# HỆ THỐNG DỰ ĐOÁN NGUY CƠ ĐỘT QUỴ BẰNG MACHINE LEARNING
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, roc_curve, ConfusionMatrixDisplay
)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CHƯƠNG 3: PHÂN TÍCH VÀ TIỀN XỬ LÝ DỮ LIỆU
# ============================================================

# ----------------------------------------------------------
# 3.1 Nạp và tổng quan dữ liệu
# ----------------------------------------------------------
DATA_PATH = 'healthcare-dataset-stroke-data.csv'   # <- đổi path nếu cần
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("3.1 TỔNG QUAN BỘ DỮ LIỆU")
print("=" * 60)
print(f"Kích thước:  {df.shape[0]} hàng x {df.shape[1]} cột")
print(f"\nKiểu dữ liệu từng cột:")
print(df.dtypes)
print(f"\nPhân bố nhãn (stroke):")
print(df['stroke'].value_counts())
print(f"Tỷ lệ đột quỵ: {df['stroke'].mean()*100:.2f}%")

# ----------------------------------------------------------
# 3.2.1 Làm sạch dữ liệu
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("3.2.1 LÀM SẠCH DỮ LIỆU")
print("=" * 60)

# Chuyển cột bmi về float (dataset gốc có giá trị 'N/A' dạng string)
df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')

print("Số giá trị thiếu trước khi xử lý:")
print(df.isnull().sum())

# Điền giá trị thiếu của bmi bằng trung vị
bmi_median = df['bmi'].median()
df['bmi'] = df['bmi'].fillna(bmi_median)
print(f"\nĐiền {df['bmi'].isna().sum()} giá trị thiếu của cột bmi bằng median = {bmi_median:.2f}")

# Loại bỏ cột id (không có ý nghĩa dự đoán)
df = df.drop(columns=['id'])

# Loại bỏ 1 dòng gender='Other' (quá ít, gây lỗi khi OHE)
df = df[df['gender'] != 'Other'].reset_index(drop=True)

print(f"\nSố giá trị thiếu sau khi xử lý: {df.isnull().sum().sum()}")
print(f"Kích thước sau làm sạch: {df.shape}")

# Hình 1: Phân bố BMI trước và sau khi xử lý (minh họa bằng histogram)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(df['bmi'], bins=40, color='steelblue', edgecolor='white')
axes[0].set_title('Phân bố BMI (sau khi fill median)')
axes[0].set_xlabel('BMI')
axes[0].set_ylabel('Số lượng')
axes[1].pie(df['stroke'].value_counts(), labels=['Không đột quỵ (0)', 'Đột quỵ (1)'],
            autopct='%1.1f%%', colors=['#4CAF50', '#E24B4A'], startangle=90)
axes[1].set_title('Phân bố nhãn mục tiêu (stroke)')
plt.tight_layout()
plt.savefig('fig_3_1_data_overview.png', dpi=150, bbox_inches='tight')
plt.show()
print("Đã lưu: fig_3_1_data_overview.png")

# ----------------------------------------------------------
# 3.2.2 Mã hóa dữ liệu phân loại (One-Hot Encoding)
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("3.2.2 ONE-HOT ENCODING")
print("=" * 60)

cat_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
print("Các cột phân loại được mã hóa:", cat_cols)

df_before = df[cat_cols].head(3)
print("\nDữ liệu gốc (3 dòng đầu):")
print(df_before)

df_enc = pd.get_dummies(df, columns=cat_cols, drop_first=False)
df_enc = df_enc.astype(float)

print(f"\nSố cột sau OHE: {df_enc.shape[1]}")
print("Các cột mới:", [c for c in df_enc.columns if c not in df.columns])

# ----------------------------------------------------------
# 3.2.3 Chuẩn hóa dữ liệu số (StandardScaler)
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("3.2.3 CHUẨN HÓA DỮ LIỆU (StandardScaler)")
print("=" * 60)

X = df_enc.drop(columns=['stroke']).copy()
y = df_enc['stroke'].astype(int)

num_cols = ['age', 'avg_glucose_level', 'bmi']
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

print("Chuẩn hóa 3 cột số:", num_cols)
print(f"Giá trị trung bình (mean): {dict(zip(num_cols, [round(v,4) for v in scaler.mean_]))}")
print(f"Độ lệch chuẩn (std):       {dict(zip(num_cols, [round(v,4) for v in scaler.scale_]))}")
print(f"\nVí dụ sau chuẩn hóa (3 dòng đầu):\n{X[num_cols].head(3)}")

# Hình 2: Phân bố trước và sau chuẩn hóa
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(df['age'], bins=30, color='steelblue', edgecolor='white')
axes[0].set_title('Phân bố Age (trước chuẩn hóa)')
axes[0].set_xlabel('Giá trị gốc')
axes[1].hist(X['age'], bins=30, color='coral', edgecolor='white')
axes[1].set_title('Phân bố Age (sau StandardScaler)')
axes[1].set_xlabel('Giá trị đã chuẩn hóa')
plt.tight_layout()
plt.savefig('fig_3_2_standardscaler.png', dpi=150, bbox_inches='tight')
plt.show()
print("Đã lưu: fig_3_2_standardscaler.png")

# ----------------------------------------------------------
# 3.2.5 Chia tập dữ liệu (80/20)
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("3.2.5 CHIA TẬP DỮ LIỆU (80/20, stratify=y)")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} mẫu  |  Test: {X_test.shape[0]} mẫu")
print(f"Train stroke=1: {y_train.sum()} ({y_train.mean()*100:.1f}%)")
print(f"Test  stroke=1: {y_test.sum()}  ({y_test.mean()*100:.1f}%)")

# ----------------------------------------------------------
# 3.2.4 Xử lý mất cân bằng dữ liệu (SMOTE)
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("3.2.4 XỬ LÝ MẤT CÂN BẰNG DỮ LIỆU (SMOTE)")
print("=" * 60)
print("  Lưu ý: SMOTE chỉ áp dụng trên TẬP TRAIN để tránh data leakage")

sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train.values, y_train.values)

print(f"Trước SMOTE: {dict(pd.Series(y_train).value_counts().to_dict())}")
print(f"Sau SMOTE:   {dict(zip([0,1], [int((y_train_res==0).sum()), int((y_train_res==1).sum())]))}")
print(f"Tổng mẫu train sau SMOTE: {X_train_res.shape[0]}")

# Hình 3: Trước và sau SMOTE
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
before_counts = pd.Series(y_train).value_counts().sort_index()
after_counts  = pd.Series(y_train_res).value_counts().sort_index()
axes[0].bar(['Không ĐQ (0)', 'Đột quỵ (1)'], before_counts.values,
             color=['#4CAF50','#E24B4A'], edgecolor='white')
axes[0].set_title('Trước SMOTE')
axes[0].set_ylabel('Số mẫu')
for i, v in enumerate(before_counts.values):
    axes[0].text(i, v+20, str(v), ha='center', fontweight='bold')
axes[1].bar(['Không ĐQ (0)', 'Đột quỵ (1)'], after_counts.values,
             color=['#4CAF50','#E24B4A'], edgecolor='white')
axes[1].set_title('Sau SMOTE')
for i, v in enumerate(after_counts.values):
    axes[1].text(i, v+20, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('fig_3_3_smote.png', dpi=150, bbox_inches='tight')
plt.show()
print("Đã lưu: fig_3_3_smote.png")

feat_names = list(X.columns)
print(f"\nTên đặc trưng ({len(feat_names)} features): {feat_names}")

# ============================================================
# CHƯƠNG 4: XÂY DỰNG VÀ ĐÁNH GIÁ MÔ HÌNH
# ============================================================

print("\n" + "=" * 60)
print("CHƯƠNG 4: XÂY DỰNG VÀ ĐÁNH GIÁ MÔ HÌNH")
print("=" * 60)

# ----------------------------------------------------------
# 4.2 - 4.5  Huấn luyện 4 mô hình
# ----------------------------------------------------------
models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000, C=1.0, random_state=42),
    'Decision Tree': DecisionTreeClassifier(
        max_depth=6, random_state=42),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, max_depth=8, random_state=42),
    'XGBoost': XGBClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1,
        eval_metric='logloss', random_state=42, verbosity=0),
}

results = {}
trained_models = {}

for name, model in models.items():
    print(f"\n--- Huấn luyện {name} ---")
    model.fit(X_train_res, y_train_res)
    trained_models[name] = model

    y_pred = model.predict(X_test.values)
    y_prob = model.predict_proba(X_test.values)[:, 1]

    acc  = round(accuracy_score(y_test, y_pred) * 100, 2)
    pre  = round(precision_score(y_test, y_pred, zero_division=0) * 100, 2)
    rec  = round(recall_score(y_test, y_pred) * 100, 2)
    f1   = round(f1_score(y_test, y_pred) * 100, 2)
    auc  = round(roc_auc_score(y_test, y_prob), 4)

    results[name] = {'Accuracy': acc, 'Precision': pre,
                     'Recall': rec, 'F1': f1, 'AUC-ROC': auc}

    print(classification_report(y_test, y_pred,
          target_names=['Không ĐQ', 'Đột quỵ'], zero_division=0))

# ----------------------------------------------------------
# 4.6 So sánh kết quả các mô hình
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("4.6 BẢNG SO SÁNH KẾT QUẢ CÁC MÔ HÌNH")
print("=" * 60)

df_results = pd.DataFrame(results).T
df_results.index.name = 'Mô hình'
print(df_results.to_string())

# Mô hình tốt nhất theo Recall (quan trọng nhất trong y tế)
best_name = df_results['Recall'].idxmax()
print(f"\n=> Mô hình tốt nhất theo Recall: {best_name}")
print(f"   Recall = {df_results.loc[best_name, 'Recall']}%  |  AUC = {df_results.loc[best_name, 'AUC-ROC']}")

# Hình 4: So sánh các chỉ số
fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(results))
width = 0.15
metrics_plot = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC-ROC']
colors = ['#378ADD', '#3FB950', '#FF6B6B', '#F0A500', '#BC8CFF']
for i, (metric, color) in enumerate(zip(metrics_plot, colors)):
    vals = [results[m][metric] for m in results]
    bars = ax.bar(x + i * width, vals, width, label=metric,
                  color=color, edgecolor='white', alpha=0.9)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.5,
                f'{h:.1f}', ha='center', va='bottom', fontsize=7)
ax.set_xlabel('Mô hình')
ax.set_xticks(x + width * 2)
ax.set_xticklabels(list(results.keys()), rotation=10)
ax.set_ylabel('Giá trị (%)')
ax.set_title('So sánh hiệu suất các mô hình')
ax.legend(loc='upper right', fontsize=9)
ax.set_ylim(0, 110)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('fig_4_1_model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Đã lưu: fig_4_1_model_comparison.png")

# Hình 5: ROC Curve tất cả mô hình
fig, ax = plt.subplots(figsize=(8, 6))
for name, model in trained_models.items():
    y_prob = model.predict_proba(X_test.values)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = results[name]['AUC-ROC']
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc})')
ax.plot([0,1],[0,1],'k--', label='Random classifier')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve - So sánh các mô hình')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig_4_2_roc_curve.png', dpi=150, bbox_inches='tight')
plt.show()
print("Đã lưu: fig_4_2_roc_curve.png")

# Hình 6: Confusion Matrix của Logistic Regression (mô hình triển khai)
y_pred_lr = trained_models['Logistic Regression'].predict(X_test.values)
cm = confusion_matrix(y_test, y_pred_lr)
fig, ax = plt.subplots(figsize=(5, 4))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=['Không ĐQ', 'Đột quỵ'])
disp.plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Confusion Matrix - Logistic Regression')
plt.tight_layout()
plt.savefig('fig_4_3_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print("Đã lưu: fig_4_3_confusion_matrix.png")

# Hình 7: Feature Importance (Logistic Regression)
lr = trained_models['Logistic Regression']
importances = pd.Series(np.abs(lr.coef_[0]), index=feat_names).sort_values(ascending=True).tail(10)
fig, ax = plt.subplots(figsize=(8, 5))
importances.plot(kind='barh', ax=ax, color='steelblue', edgecolor='white')
ax.set_title('Top 10 đặc trưng quan trọng (Logistic Regression)')
ax.set_xlabel('Feature Importance')
plt.tight_layout()
plt.savefig('fig_4_4_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Đã lưu: fig_4_4_feature_importance.png")

# ============================================================
# 4.10.3 CASE STUDY — SHAP BAR PLOT (kiểu LIME style)
# 2 ca đột quỵ + 2 ca không đột quỵ
# ============================================================
import shap
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np

X_test_df  = pd.DataFrame(X_test,      columns=feat_names)
X_train_df = pd.DataFrame(X_train_res, columns=feat_names)

explainer        = shap.LinearExplainer(
    trained_models['Logistic Regression'],
    X_train_df,
    feature_perturbation="interventional"
)
shap_explanation = explainer(X_test_df)

# Lấy 2 ca đột quỵ và 2 ca không đột quỵ
stroke_idx    = [i for i, v in enumerate(y_test.values) if v == 1][:2]
no_stroke_idx = [i for i, v in enumerate(y_test.values) if v == 0][:2]
cases = [
    (stroke_idx[0],    'CÓ ĐỘT QUỴ — Mẫu 1'),
    (stroke_idx[1],    'CÓ ĐỘT QUỴ — Mẫu 2'),
    (no_stroke_idx[0], 'KHÔNG ĐỘT QUỴ — Mẫu 1'),
    (no_stroke_idx[1], 'KHÔNG ĐỘT QUỴ — Mẫu 2'),
]

# Tên feature thân thiện để hiển thị
feat_labels = {
    'age':                        'Tuổi',
    'hypertension':               'Tăng huyết áp',
    'heart_disease':              'Bệnh tim',
    'avg_glucose_level':          'Đường huyết TB (mg/dL)',
    'bmi':                        'BMI',
    'gender_Female':              'Giới tính: Nữ',
    'gender_Male':                'Giới tính: Nam',
    'ever_married_No':            'Hôn nhân: Chưa kết hôn',
    'ever_married_Yes':           'Hôn nhân: Đã kết hôn',
    'work_type_Govt_job':         'Nghề: Nhà nước',
    'work_type_Never_worked':     'Nghề: Chưa đi làm',
    'work_type_Private':          'Nghề: Tư nhân',
    'work_type_Self-employed':    'Nghề: Tự kinh doanh',
    'work_type_children':         'Nghề: Trẻ em',
    'Residence_type_Rural':       'Cư trú: Nông thôn',
    'Residence_type_Urban':       'Cư trú: Thành thị',
    'smoking_status_Unknown':     'Hút thuốc: Không rõ',
    'smoking_status_formerly smoked': 'Hút thuốc: Đã bỏ',
    'smoking_status_never smoked':    'Hút thuốc: Chưa hút',
    'smoking_status_smokes':          'Hút thuốc: Đang hút',
}

TOP_N = 10

for case_num, (idx, title) in enumerate(cases, 1):
    fig, ax = plt.subplots(figsize=(10, 6))

    prob = trained_models['Logistic Regression'].predict_proba(
        X_test_df.iloc[[idx]])[0, 1]

    shap_vals = pd.Series(shap_explanation.values[idx], index=feat_names)
    top       = shap_vals.abs().sort_values(ascending=False).head(TOP_N)
    features  = top.index.tolist()
    values    = shap_vals[features].values
    labels    = [feat_labels.get(f, f) for f in features]

    order  = np.argsort(values)
    values = values[order]
    labels = [labels[i] for i in order]

    colors = ['#E74C3C' if v > 0 else '#1ABC9C' for v in values]
    y_pos  = np.arange(len(values))

    ax.barh(y_pos, values, color=colors, edgecolor='white',
            linewidth=0.4, height=0.6)

    for i, v in enumerate(values):
        ha  = 'left'  if v >= 0 else 'right'
        off = 0.0005  if v >= 0 else -0.0005
        ax.text(v + off, i, f'{v:+.4f}',
                va='center', ha=ha, fontsize=9,
                color='#E74C3C' if v > 0 else '#1ABC9C')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.axvline(0, color='black', linewidth=0.9)
    ax.set_xlabel('SHAP Contribution (→ tăng nguy cơ đột quỵ)', fontsize=10)

    risk_label = 'Nguy cơ cao'      if prob >= 0.5  else \
                 'Nguy cơ trung bình' if prob >= 0.25 else 'Nguy cơ thấp'
    ax.set_title(f'Sample #{case_num} — {title}  |  {risk_label} (p = {prob:.3f})',
                 fontsize=12, fontweight='bold', pad=12)

    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#CCCCCC')
    ax.tick_params(colors='#333333')
    ax.grid(axis='x', linestyle='--', alpha=0.4, color='#CCCCCC')
    ax.set_facecolor('#FAFAFA')

    p1 = mpatches.Patch(color='#E74C3C', label='Tăng nguy cơ đột quỵ')
    p2 = mpatches.Patch(color='#1ABC9C', label='Giảm nguy cơ đột quỵ')
    ax.legend(handles=[p1, p2], loc='lower right', fontsize=9, framealpha=0.6)

    fig.patch.set_facecolor('white')
    plt.tight_layout()

    filename = f'fig_4_10_3_shap_case{case_num}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"Đã lưu: {filename}")

fig.patch.set_facecolor('white')
plt.tight_layout()
plt.savefig('fig_4_10_3_shap_casestudy.png',
            dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("Đã lưu: fig_4_10_3_shap_casestudy.png")

# ----------------------------------------------------------
# 4.10.2 SHAP Summary Plot (Logistic Regression)
# ----------------------------------------------------------
print("\n4.10.2 SHAP Summary Plot")

explainer = shap.LinearExplainer(
    trained_models['Logistic Regression'],
    X_train_df,
    feature_perturbation="interventional"
)
shap_values = explainer.shap_values(X_test_df)

# Beeswarm plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_test_df,
    feature_names=feat_names,
    max_display=12,
    show=False,
    plot_size=(10, 6)
)
plt.title("SHAP Summary Plot — Logistic Regression\n"
          "(Màu đỏ = giá trị cao, xanh = giá trị thấp · "
          "Vị trí x = mức độ ảnh hưởng đến dự đoán)",
          fontsize=11, pad=10)
plt.tight_layout()
plt.savefig('fig_4_10_2_shap_summary.png', dpi=150, bbox_inches='tight')
plt.show()
print("Đã lưu: fig_4_10_2_shap_summary.png")

# ============================================================
# XUẤT HỆ SỐ ĐỂ TÍCH HỢP VÀO TRANG WEB
# ============================================================
print("\n" + "=" * 60)
print("THÔNG SỐ TÍCH HỢP VÀO TRANG WEB (Logistic Regression)")
print("=" * 60)
lr_model = trained_models['Logistic Regression']
print(f"\nIntercept: {lr_model.intercept_[0]:.6f}")
print("\nCoefficients:")
for feat, coef in zip(feat_names, lr_model.coef_[0]):
    print(f"  '{feat}': {coef:.6f}")
print("\nScaler params:")
print(f"  age   -> mean={scaler.mean_[0]:.4f}, std={scaler.scale_[0]:.4f}")
print(f"  gluc  -> mean={scaler.mean_[1]:.4f}, std={scaler.scale_[1]:.4f}")
print(f"  bmi   -> mean={scaler.mean_[2]:.4f}, std={scaler.scale_[2]:.4f}")

print("\nHoàn thành! Các file hình ảnh đã được lưu.")
