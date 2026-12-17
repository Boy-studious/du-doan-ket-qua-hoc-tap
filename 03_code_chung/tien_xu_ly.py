"""Tạo Pipeline tiền xử lý để hạn chế Data Leakage."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from phien_ban_du_lieu import COT_DANH_MUC


def tao_tien_xu_ly(X):
    """Xử lý dữ liệu số và dữ liệu phân loại."""

    cot_cat = [
        c for c in X.columns
        if c in COT_DANH_MUC
    ]

    cot_num = [
        c for c in X.columns
        if c not in cot_cat
    ]

    cac_buoc = []

    # Xử lý dữ liệu số
    if cot_num:
        xu_ly_so = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        cac_buoc.append(
            ("numeric", xu_ly_so, cot_num)
        )

    # Xử lý dữ liệu phân loại
    if cot_cat:
        xu_ly_cat = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])

        cac_buoc.append(
            ("categorical", xu_ly_cat, cot_cat)
        )

    if not cac_buoc:
        raise ValueError(
            "Không có cột dữ liệu để tiền xử lý."
        )

    return ColumnTransformer(
        transformers=cac_buoc,
        remainder="drop"
    )