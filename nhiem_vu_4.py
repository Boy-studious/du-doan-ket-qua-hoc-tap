"""Nhiệm vụ 4: mô hình cơ sở, CV trên Train và đánh giá một lần trên Test."""
import json
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "03_code_chung"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import (KFold, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from dac_trung import (COT_CO_DIEM_HK2, COT_DIEM_HK2, COT_NHAN_3_LOP,
                       doc_du_lieu_sach, tao_tien_xu_ly_nv3)
from ham_chung import (RANDOM_STATE, TEST_SIZE, danh_gia_hoi_quy,
                       danh_gia_phan_loai, ghi_ket_qua)

warnings.filterwarnings("ignore", category=FutureWarning)
OUT = os.path.join(ROOT, "05_ket_qua")
os.makedirs(OUT, exist_ok=True)
RESULT = os.path.join(OUT, "ket_qua_NV4.csv")
CV_RESULT = os.path.join(OUT, "ket_qua_NV4_cv.csv")
if os.path.exists(RESULT):
    os.remove(RESULT)

cv_rows = []
class_spaces = {
    "KNN": (KNeighborsClassifier(), {
        "mo_hinh__n_neighbors": [5, 9, 15, 21, 31],
        "mo_hinh__weights": ["uniform", "distance"],
        "mo_hinh__p": [1, 2],
    }, 10),
    "DecisionTree": (DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE), {
        "mo_hinh__max_depth": [None, 4, 8, 12, 20],
        "mo_hinh__min_samples_leaf": [1, 2, 5, 10],
        "mo_hinh__criterion": ["gini", "entropy", "log_loss"],
    }, 15),
}

for version in ("A", "B"):
    X, y, split = doc_du_lieu_sach(version)
    train, test = split.eq("train"), split.eq("test")
    Xtr, Xte = X.loc[train], X.loc[test]
    ytr, yte = y.loc[train, COT_NHAN_3_LOP], y.loc[test, COT_NHAN_3_LOP]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    # Baseline NV4: cố định cấu hình, CV chỉ trên Train.
    base = Pipeline([("tien_xu_ly", tao_tien_xu_ly_nv3(Xtr)),
                     ("mo_hinh", LogisticRegression(max_iter=3000, class_weight="balanced"))])
    scores = cross_val_score(base, Xtr, ytr, cv=cv, scoring="f1_macro", n_jobs=-1)
    base.fit(Xtr, ytr)
    metrics = danh_gia_phan_loai(base, Xte, yte)
    ghi_ket_qua("ket_qua_NV4.csv", "LogisticRegression_baseline", "phan_loai", version,
                metrics, thanh_vien="NV4")
    cv_rows.append({"model": "LogisticRegression_baseline", "task": "phan_loai",
                    "version": version, "cv_metric": "f1_macro", "cv_mean": scores.mean(),
                    "cv_std": scores.std(), "best_params": "cấu hình baseline cố định"})

    for name, (estimator, params, n_iter) in class_spaces.items():
        pipe = Pipeline([("tien_xu_ly", tao_tien_xu_ly_nv3(Xtr)), ("mo_hinh", estimator)])
        search = RandomizedSearchCV(pipe, params, n_iter=n_iter, scoring="f1_macro", cv=cv,
                                    random_state=RANDOM_STATE, n_jobs=-1, refit=True)
        search.fit(Xtr, ytr)
        metrics = danh_gia_phan_loai(search.best_estimator_, Xte, yte)
        ghi_ket_qua("ket_qua_NV4.csv", name, "phan_loai", version, metrics, thanh_vien="NV4")
        cv_rows.append({"model": name, "task": "phan_loai", "version": version,
                        "cv_metric": "f1_macro", "cv_mean": search.best_score_,
                        "cv_std": search.cv_results_["std_test_score"][search.best_index_],
                        "best_params": json.dumps(search.best_params_, ensure_ascii=False, default=str)})

    # Hồi quy: chỉ quan sát có điểm HK2 dương, dùng đúng cột tap đã cố định ở NV3.
    valid = y[COT_CO_DIEM_HK2].eq(1)
    reg_train = train & valid
    reg_test = test & valid
    Xrtr, Xrte = X.loc[reg_train], X.loc[reg_test]
    yrtr = y.loc[reg_train, COT_DIEM_HK2]
    yrte = y.loc[reg_test, COT_DIEM_HK2]
    reg = Pipeline([("tien_xu_ly", tao_tien_xu_ly_nv3(Xrtr)),
                    ("mo_hinh", LinearRegression())])
    reg_cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(reg, Xrtr, yrtr, cv=reg_cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    reg.fit(Xrtr, yrtr)
    metrics = danh_gia_hoi_quy(reg, Xrte, yrte)
    ghi_ket_qua("ket_qua_NV4.csv", "LinearRegression_baseline", "hoi_quy",
                version, metrics, thanh_vien="NV4")
    cv_rows.append({"model": "LinearRegression_baseline", "task": "hoi_quy",
                    "version": version, "cv_metric": "RMSE", "cv_mean": -scores.mean(),
                    "cv_std": scores.std(), "best_params": "cấu hình baseline cố định"})

pd.DataFrame(cv_rows).to_csv(CV_RESULT, index=False, encoding="utf-8-sig")
results = pd.read_csv(RESULT)
lines = ["# NHIỆM VỤ 4: MÔ HÌNH NHÓM CƠ SỞ", "",
         "## Thiết lập", "",
         "Phân loại sử dụng Logistic Regression làm baseline, KNN và Decision Tree; hồi quy điểm HK2 dùng Linear Regression baseline. KNN và Decision Tree được chọn tham số bằng RandomizedSearchCV 3-fold, tối ưu macro-F1. Linear Regression được đánh giá bằng 3-fold CV với RMSE. Mọi CV chỉ dùng Train; Test 20% được đánh giá một lần. Cùng cách chia stratified, random_state=42 được kế thừa từ NV3.", "",
         "Hồi quy chỉ dùng các quan sát có điểm HK2 > 0. Pipeline mã hóa danh mục và chuẩn hóa số được fit bên trong tập train. B chỉ chứa thông tin đầu vào và kết quả HK1, không đưa biến HK2 vào X.", "",
         "## Kết quả Test", "",
         "| Bài toán | Phiên bản | Mô hình | Accuracy | F1 macro | Recall Dropout | MAE | RMSE | R² |", "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
for _, r in results.iterrows():
    def fmt(k): return "—" if pd.isna(r.get(k)) else f"{float(r[k]):.3f}"
    lines.append(f"| {r['task']} | {r['version']} | {r['model']} | {fmt('accuracy')} | {fmt('f1_macro')} | {fmt('recall_dropout')} | {fmt('mae')} | {fmt('rmse')} | {fmt('r2')} |")
lines += ["", "## Cross-Validation và tham số", "",
          "Kết quả từng fold/tóm tắt CV và tham số tốt nhất nằm trong `05_ket_qua/ket_qua_NV4_cv.csv`. Chạy lại `python nhiem_vu_4.py` để tái tạo bảng Test, CV và báo cáo.", "",
          "## Diễn giải", "",
          "So sánh mô hình bằng macro-F1 và Recall Dropout cùng Accuracy; lớp Enrolled có thể khó phân biệt do trạng thái chưa kết thúc khóa học. Với hồi quy, so sánh RMSE/MAE/R² với các mô hình NV5 trên cùng tập Test. Kết luận mô hình tốt nhất chỉ áp dụng cho cách chia hiện tại; khác biệt nhỏ không chứng minh ưu thế thống kê.", ""]
with open(os.path.join(ROOT, "06_bao_cao", "BAO_CAO_NHIEM_VU_4.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Đã lưu kết quả Test NV4:", RESULT)
print("Đã lưu Cross-Validation trên Train:", CV_RESULT)
print("Đã tạo báo cáo:", os.path.join(ROOT, "06_bao_cao", "BAO_CAO_NHIEM_VU_4.md"))
