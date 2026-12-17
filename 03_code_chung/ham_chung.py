"""
Các hàm dùng chung.
Tiền xử lý phải được fit trong Pipeline sau khi chia Train/Test.
"""

import glob
import json
import os
import re

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from phien_ban_du_lieu import NHAN

RANDOM_STATE = 42
TEST_SIZE = 0.20
THU_TU_NHAN = [0, 1, 2]
TEN_LOP = ["Dropout", "Enrolled", "Graduate"]

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def doc_du_lieu_tho(goc=GOC, ten_file="data.csv"):
    """Đọc dữ liệu CSV UCI, sử dụng dấu phân cách ';'."""
    duong_dan = os.path.join(goc, "01_du_lieu_tho", ten_file)

    if not os.path.isfile(duong_dan):
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {duong_dan}")

    df = pd.read_csv(duong_dan, sep=";")
    df.columns = [
        str(c).replace("\t", " ").strip()
        for c in df.columns
    ]

    if df.columns.duplicated().any():
        raise ValueError("Dữ liệu có tên cột bị trùng sau khi chuẩn hóa.")

    return df


def kiem_tra_du_lieu(df):
    """Kiểm tra cấu trúc, nhãn, dữ liệu thiếu và dòng trùng."""
    if "Target" not in df.columns:
        raise ValueError("Không tìm thấy cột Target.")

    if df["Target"].isna().any():
        raise ValueError("Cột Target có giá trị thiếu.")

    nhan_thuc_te = set(df["Target"].unique())
    nhan_hop_le = set(NHAN)

    nhan_khong_hop_le = nhan_thuc_te - nhan_hop_le

    if nhan_khong_hop_le:
        raise ValueError(
            f"Có nhãn Target không hợp lệ: {nhan_khong_hop_le}"
        )

    return {
        "so_dong": int(df.shape[0]),
        "so_cot": int(df.shape[1]),
        "du_lieu_thieu": int(df.isna().sum().sum()),
        "dong_trung_lap": int(df.duplicated().sum()),
        "phan_bo_target": df["Target"].value_counts().to_dict(),
    }


def ma_hoa_nhan(cot_target):
    """Mã hóa Dropout/Enrolled/Graduate thành 0/1/2."""
    if cot_target.isna().any():
        raise ValueError("Target có giá trị thiếu.")

    nhan_la = set(cot_target.unique())
    nhan_khong_hop_le = nhan_la - set(NHAN)

    if nhan_khong_hop_le:
        raise ValueError(
            f"Nhãn Target không hợp lệ: {nhan_khong_hop_le}"
        )

    return cot_target.map(NHAN).astype(int)


def chia_train_test(
    X,
    y,
    test_size=TEST_SIZE,
    phan_tang=True,
    random_state=RANDOM_STATE
):
    """Chia Train/Test; sử dụng stratify cho bài toán phân loại."""
    if len(X) != len(y):
        raise ValueError("X và y không có cùng số lượng mẫu.")

    if not 0 < test_size < 1:
        raise ValueError("test_size phải nằm trong khoảng 0 đến 1.")

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if phan_tang else None
    )


def danh_gia_phan_loai(model, X_test, y_test):
    """Đánh giá mô hình phân loại đa lớp."""
    y_pred = model.predict(X_test)
    labels = THU_TU_NHAN

    p, r, f, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0
    )

    kq = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(
            precision_score(
                y_test,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_test,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_test,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),
    }

    for i, ten_lop in enumerate(TEN_LOP):
        kq[f"precision_{ten_lop.lower()}"] = float(p[i])
        kq[f"recall_{ten_lop.lower()}"] = float(r[i])
        kq[f"f1_{ten_lop.lower()}"] = float(f[i])

    # ROC-AUC đa lớp One-vs-Rest
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_test)

            kq["roc_auc_ovr_macro"] = float(
                roc_auc_score(
                    y_test,
                    proba,
                    labels=labels,
                    multi_class="ovr",
                    average="macro"
                )
            )
        except ValueError:
            kq["roc_auc_ovr_macro"] = np.nan
    else:
        kq["roc_auc_ovr_macro"] = np.nan

    kq["confusion_matrix_json"] = json.dumps(
        confusion_matrix(
            y_test,
            y_pred,
            labels=labels
        ).tolist()
    )

    kq["class_order"] = ",".join(TEN_LOP)

    return kq


def danh_gia_hoi_quy(model, X_test, y_test):
    """Đánh giá mô hình hồi quy bằng MAE, MSE, RMSE và R²."""
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)

    return {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_test, y_pred)),
    }


def ghi_ket_qua(
    ten_file,
    ten_mo_hinh,
    bai_toan,
    phien_ban,
    chi_so,
    thanh_vien="NV1",
    goc=GOC,
    random_state=RANDOM_STATE,
    test_size=TEST_SIZE
):
    """Lưu kết quả mỗi lần chạy thành một dòng CSV."""
    if not ten_file.endswith(".csv"):
        ten_file += ".csv"

    thu_muc = os.path.join(goc, "05_ket_qua")
    os.makedirs(thu_muc, exist_ok=True)

    duong_dan = os.path.join(thu_muc, ten_file)

    dong = {
        "member": thanh_vien,
        "model": ten_mo_hinh,
        "task": bai_toan,
        "version": phien_ban.upper(),
        "random_state": random_state,
        "test_size": test_size,
        **chi_so
    }

    moi = pd.DataFrame([dong])

    if os.path.exists(duong_dan):
        cu = pd.read_csv(duong_dan)

        khoa = ["member", "model", "task", "version"]

        for c in khoa:
            if c not in cu.columns:
                cu[c] = ""

        trung = pd.Series(True, index=cu.index)

        for c in khoa:
            trung &= cu[c].astype(str).eq(str(dong[c]))

        cu = cu.loc[~trung]

        moi = pd.concat(
            [cu, moi],
            ignore_index=True,
            sort=False
        )

    moi.to_csv(
        duong_dan,
        index=False,
        encoding="utf-8-sig"
    )

    return duong_dan


def gop_ket_qua(thu_muc=None):
    """Tổng hợp kết quả từ các thành viên."""
    thu_muc = thu_muc or os.path.join(GOC, "05_ket_qua")

    # Chỉ lấy file kết quả Test của thành viên (ví dụ ket_qua_NV4.csv).
    # Không lấy các bảng phụ như ket_qua_NV4_cv.csv.
    cac_file = sorted(
        f for f in glob.glob(os.path.join(thu_muc, "ket_qua_NV*.csv"))
        if re.fullmatch(r"ket_qua_NV\d+\.csv", os.path.basename(f))
    )

    if not cac_file:
        raise FileNotFoundError(
            f"Không tìm thấy ket_qua_NV*.csv trong {thu_muc}"
        )

    bang = []

    for f in cac_file:
        d = pd.read_csv(f)
        d["source_file"] = os.path.basename(f)
        bang.append(d)

    return pd.concat(
        bang,
        ignore_index=True,
        sort=False
    )


def bang_so_sanh(df_gop, bai_toan, phien_ban):
    """Lọc và tạo bảng so sánh mô hình theo A/B."""
    d = df_gop[
        (df_gop["task"] == bai_toan)
        & (df_gop["version"] == phien_ban.upper())
    ].copy()

    cot_bo = [
        "confusion_matrix_json",
        "source_file"
    ]

    return d.drop(
        columns=[c for c in cot_bo if c in d.columns]
    )
