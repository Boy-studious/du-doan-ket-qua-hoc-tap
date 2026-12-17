"""
NHIỆM VỤ 5 – Mô hình nâng cao (module dùng chung).

File này chỉ BỔ SUNG, không sửa file của Nhiệm vụ 1, 3, 4. Dùng lại:
- tao_tien_xu_ly_nv3, doc_du_lieu_sach (dac_trung.py)
- danh_gia_phan_loai, danh_gia_hoi_quy, ghi_ket_qua (ham_chung.py)

Quy ước:
- Mọi mô hình nằm trong Pipeline [tiền xử lý -> mô hình]; chỉ fit trên tập Train.
- Tối ưu tham số bằng RandomizedSearchCV / GridSearchCV với Cross-Validation chỉ trên Train.
- Mất cân bằng lớp: class_weight="balanced" (RF, SVM) hoặc sample_weight cân bằng (XGBoost).
- XGBoost: nếu chưa cài thư viện `xgboost`, tự động dùng HistGradientBoosting của scikit-learn
  (cũng là boosting trên cây, có sample_weight) và GHI RÕ tên mô hình thực tế trong kết quả.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from dac_trung import tao_tien_xu_ly_nv3

RANDOM_STATE = 42

try:  # XGBoost là thư viện ngoài (pip install xgboost)
    from xgboost import XGBClassifier, XGBRegressor

    CO_XGBOOST = True
except ImportError:  # pragma: no cover
    CO_XGBOOST = False


# ---------------------------------------------------------------------------
# 1. Mô hình + không gian tham số
# ---------------------------------------------------------------------------
# Mỗi mục: ten -> dict(tao_mo_hinh, luoi_tham_so, dung_sample_weight, ten_thuc_te)
def danh_sach_phan_loai():
    ds = {
        "RandomForest": dict(
            tao=lambda: RandomForestClassifier(
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1),
            luoi={
                "mo_hinh__n_estimators": [200, 300, 500],
                "mo_hinh__max_depth": [None, 8, 12, 20],
                "mo_hinh__min_samples_leaf": [1, 2, 4, 8],
                "mo_hinh__max_features": ["sqrt", "log2", 0.3],
            },
            sample_weight=False, n_iter=25, ten_thuc_te="RandomForestClassifier"),
        "SVM": dict(
            tao=lambda: SVC(kernel="rbf", class_weight="balanced",
                            probability=False, random_state=RANDOM_STATE),
            luoi={
                "mo_hinh__C": [0.3, 1, 3, 10, 30],
                "mo_hinh__gamma": ["scale", 0.003, 0.01, 0.03],
            },
            sample_weight=False, n_iter=20, ten_thuc_te="SVC(rbf)"),
    }
    if CO_XGBOOST:
        ds["XGBoost"] = dict(
            tao=lambda: XGBClassifier(
                objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
                random_state=RANDOM_STATE, n_jobs=2, verbosity=0),
            luoi={
                "mo_hinh__n_estimators": [150, 300, 500],
                "mo_hinh__max_depth": [3, 4, 6],
                "mo_hinh__learning_rate": [0.02, 0.05, 0.1],
                "mo_hinh__subsample": [0.7, 0.9, 1.0],
                "mo_hinh__colsample_bytree": [0.5, 0.8, 1.0],
                "mo_hinh__min_child_weight": [1, 3, 5],
                "mo_hinh__reg_lambda": [1, 5, 10],
            },
            sample_weight=True, n_iter=30, ten_thuc_te="XGBClassifier")
    else:
        ds["XGBoost"] = dict(
            tao=lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE, early_stopping=False),
            luoi={
                "mo_hinh__max_iter": [100, 200, 300],
                "mo_hinh__max_depth": [3, 4, 6],
                "mo_hinh__learning_rate": [0.03, 0.05, 0.1],
                "mo_hinh__min_samples_leaf": [10, 20, 40],
                "mo_hinh__l2_regularization": [0, 1, 10],
            },
            sample_weight=True, n_iter=30,
            ten_thuc_te="HistGradientBoostingClassifier (thay XGBoost vì chưa cài xgboost)")
    return ds


def danh_sach_hoi_quy():
    ds = {
        "RandomForest": dict(
            tao=lambda: RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            luoi={
                "mo_hinh__n_estimators": [200, 300, 500],
                "mo_hinh__max_depth": [None, 8, 12, 20],
                "mo_hinh__min_samples_leaf": [1, 2, 4, 8],
                "mo_hinh__max_features": ["sqrt", "log2", 0.3, 0.5],
            },
            n_iter=25, ten_thuc_te="RandomForestRegressor"),
        "GradientBoosting": dict(
            tao=lambda: GradientBoostingRegressor(random_state=RANDOM_STATE),
            luoi={
                "mo_hinh__n_estimators": [100, 200, 300],
                "mo_hinh__learning_rate": [0.02, 0.05, 0.1],
                "mo_hinh__max_depth": [2, 3, 4],
                "mo_hinh__subsample": [0.7, 0.85, 1.0],
                "mo_hinh__min_samples_leaf": [1, 5, 10],
            },
            n_iter=25, ten_thuc_te="GradientBoostingRegressor"),
    }
    if CO_XGBOOST:
        ds["XGBoost"] = dict(
            tao=lambda: XGBRegressor(tree_method="hist", random_state=RANDOM_STATE,
                                     n_jobs=2, verbosity=0),
            luoi={
                "mo_hinh__n_estimators": [150, 300, 500],
                "mo_hinh__max_depth": [3, 4, 6],
                "mo_hinh__learning_rate": [0.02, 0.05, 0.1],
                "mo_hinh__subsample": [0.7, 0.9, 1.0],
                "mo_hinh__colsample_bytree": [0.5, 0.8, 1.0],
                "mo_hinh__min_child_weight": [1, 3, 5],
                "mo_hinh__reg_lambda": [1, 5, 10],
            },
            n_iter=30, ten_thuc_te="XGBRegressor")
    else:
        ds["XGBoost"] = dict(
            tao=lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE, early_stopping=False),
            luoi={
                "mo_hinh__max_iter": [100, 200, 300],
                "mo_hinh__max_depth": [3, 4, 6],
                "mo_hinh__learning_rate": [0.03, 0.05, 0.1],
                "mo_hinh__min_samples_leaf": [10, 20, 40],
                "mo_hinh__l2_regularization": [0, 1, 10],
            },
            n_iter=30,
            ten_thuc_te="HistGradientBoostingRegressor (thay XGBoost vì chưa cài xgboost)")
    return ds


# ---------------------------------------------------------------------------
# 2. Pipeline + tối ưu tham số
# ---------------------------------------------------------------------------
def tao_pipeline(X_train, mo_hinh):
    """Pipeline [tiền xử lý NV3 -> mô hình]. Ép đầu ra dày (dense) cho mô hình boosting."""
    tien_xu_ly = tao_tien_xu_ly_nv3(X_train)
    tien_xu_ly.set_params(sparse_threshold=0.0)
    return Pipeline([("tien_xu_ly", tien_xu_ly), ("mo_hinh", mo_hinh)])


def toi_uu_tham_so(X_train, y_train, cau_hinh, bai_toan, cv_folds=3):
    """RandomizedSearchCV trên Train; trả về (search đã fit, best_pipeline đã refit trên toàn Train)."""
    pipe = tao_pipeline(X_train, cau_hinh["tao"]())
    if bai_toan == "phan_loai":
        cv = StratifiedKFold(cv_folds, shuffle=True, random_state=RANDOM_STATE)
        cham = "f1_macro"
    else:
        cv = KFold(cv_folds, shuffle=True, random_state=RANDOM_STATE)
        cham = "neg_root_mean_squared_error"

    tim = RandomizedSearchCV(pipe, cau_hinh["luoi"], n_iter=cau_hinh["n_iter"], scoring=cham,
                             cv=cv, random_state=RANDOM_STATE, n_jobs=2, refit=True)
    fit_params = {}
    if bai_toan == "phan_loai" and cau_hinh.get("sample_weight"):
        # Xử lý mất cân bằng lớp bằng sample_weight (trọng số ngược tần suất lớp)
        fit_params["mo_hinh__sample_weight"] = compute_sample_weight("balanced", y_train)
    tim.fit(X_train, y_train, **fit_params)
    return tim, fit_params


def bat_xac_suat_svm(pipeline_tot, X_train, y_train):
    """SVC chỉ có predict_proba khi probability=True: refit tham số tốt nhất để tính ROC-AUC."""
    tham_so = pipeline_tot.named_steps["mo_hinh"].get_params()
    tham_so["probability"] = True
    mo_hinh = SVC(**tham_so)
    pipe = tao_pipeline(X_train, mo_hinh)
    pipe.fit(X_train, y_train)
    return pipe


# ---------------------------------------------------------------------------
# 3. Feature importance
# ---------------------------------------------------------------------------
_recall_dropout = make_scorer(
    lambda y, p: recall_score(y, p, labels=[0], average="macro", zero_division=0))


def tinh_tam_quan_trong(pipeline, X_test, y_test, bai_toan, n_repeats=10):
    """Permutation importance trên tập Test, tính theo CỘT GỐC (tức là gộp các cột one-hot
    của cùng một biến về một dòng) – dễ diễn giải và không thiên lệch về biến nhiều giá trị
    như độ quan trọng theo impurity của cây.

    Phân loại: giảm macro-F1 và giảm Recall lớp Dropout khi xáo trộn một biến.
    Hồi quy:   giảm R² khi xáo trộn một biến.
    """
    if bai_toan == "phan_loai":
        cham = {"f1_macro": "f1_macro", "recall_dropout": _recall_dropout}
    else:
        cham = {"r2": "r2"}
    kq = permutation_importance(pipeline, X_test, y_test, scoring=cham, n_repeats=n_repeats,
                                random_state=RANDOM_STATE, n_jobs=2)
    bang = pd.DataFrame({"dac_trung": X_test.columns})
    for ten, v in kq.items():
        bang[f"{ten}_giam_mean"] = v["importances_mean"]
        bang[f"{ten}_giam_std"] = v["importances_std"]
    cot_chinh = "f1_macro_giam_mean" if bai_toan == "phan_loai" else "r2_giam_mean"
    return bang.sort_values(cot_chinh, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Độ quan trọng theo NHÓM đặc trưng (khắc phục việc các cột tương quan chia nhỏ điểm quan trọng)
# ---------------------------------------------------------------------------
NHOM_DAC_TRUNG = {
    "Kết quả học kỳ 1": ["Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
                         "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
                         "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)",
                         "ty_le_dat_hk1", "so_mon_khong_dat_hk1", "ty_le_dat_tren_danh_gia_hk1",
                         "khong_dang_ky_hk1", "khong_dat_mon_nao_hk1"],
    "Ngành học": ["Course"],
    "Điểm đầu vào & hình thức tuyển sinh": ["Previous qualification", "Previous qualification (grade)",
                                           "Admission grade", "Application mode", "Application order"],
    "Cá nhân (tuổi, giới, hôn nhân...)": ["Age at enrollment", "Gender", "Marital status", "Nacionality",
                                         "International", "Displaced", "Educational special needs",
                                         "Daytime/evening attendance"],
    "Gia đình (học vấn, nghề cha mẹ)": ["Mother's qualification", "Father's qualification",
                                       "Mother's occupation", "Father's occupation"],
    "Kinh tế vĩ mô": ["Unemployment rate", "Inflation rate", "GDP"],
}


def tinh_tam_quan_trong_nhom(pipeline, X_test, y_test, bai_toan, n_repeats=10):
    """Xáo trộn đồng thời cả nhóm cột (cùng hàng) rồi đo mức giảm điểm trên Test."""
    from sklearn.metrics import f1_score, r2_score

    def diem(X):
        p = pipeline.predict(X)
        if bai_toan == "phan_loai":
            return (f1_score(y_test, p, average="macro"),
                    recall_score(y_test, p, labels=[0], average="macro", zero_division=0))
        return (r2_score(y_test, p),)

    goc = np.array(diem(X_test))
    rng = np.random.RandomState(RANDOM_STATE)
    ten_cot = ["f1_macro_giam", "recall_dropout_giam"] if bai_toan == "phan_loai" else ["r2_giam"]
    dong = []
    for nhom, cot in NHOM_DAC_TRUNG.items():
        cot = [c for c in cot if c in X_test.columns]
        if not cot:
            continue
        giam = []
        for _ in range(n_repeats):
            Xp = X_test.copy()
            Xp[cot] = X_test[cot].iloc[rng.permutation(len(X_test))].values
            giam.append(goc - np.array(diem(Xp)))
        giam = np.array(giam)
        d = {"nhom": nhom, "so_cot": len(cot)}
        for i, t in enumerate(ten_cot):
            d[t + "_mean"], d[t + "_std"] = giam[:, i].mean(), giam[:, i].std()
        dong.append(d)
    return pd.DataFrame(dong).sort_values(ten_cot[0] + "_mean", ascending=False).reset_index(drop=True)
