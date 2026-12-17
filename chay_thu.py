"""Chạy kiểm tra bộ khung (Nhiệm vụ 1): Logistic Regression baseline trên phiên bản A và B.

Chạy:  python chay_thu.py            (cả A và B)
       python chay_thu.py A          (chỉ một phiên bản)
Kết quả ghi vào 05_ket_qua/ket_qua_NV1.csv. Đây là baseline kiểm tra bộ khung,
dùng bộ tiền xử lý của NV1 (tien_xu_ly.py); kết quả chính thức của LR nằm ở NV4.
"""
import os
import sys

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, "03_code_chung"))

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ham_chung import (chia_train_test, danh_gia_phan_loai, doc_du_lieu_tho, ghi_ket_qua,
                       kiem_tra_du_lieu, ma_hoa_nhan)
from phien_ban_du_lieu import kiem_tra_cot, lay_cot
from tien_xu_ly import tao_tien_xu_ly

cac_phien_ban = [a.upper() for a in sys.argv[1:]] or ["A", "B"]

df = doc_du_lieu_tho()
print("THÔNG TIN DỮ LIỆU:", kiem_tra_du_lieu(df))
y = ma_hoa_nhan(df["Target"])

for pb in cac_phien_ban:
    kiem_tra_cot(df, pb)
    X = df[lay_cot(pb)]
    X_train, X_test, y_train, y_test = chia_train_test(X, y, test_size=0.2, phan_tang=True, random_state=42)
    model = make_pipeline(tao_tien_xu_ly(X), LogisticRegression(max_iter=3000, class_weight="balanced"))
    model.fit(X_train, y_train)
    kq = danh_gia_phan_loai(model, X_test, y_test)
    print(f"\nPHIÊN BẢN {pb}: {X.shape[1]} thuộc tính | F1 macro {kq['f1_macro']:.4f} | "
          f"Recall Dropout {kq['recall_dropout']:.4f} | ROC-AUC {kq['roc_auc_ovr_macro']:.4f}")
    duong_dan = ghi_ket_qua("ket_qua_NV1.csv", "LogisticRegression_baseline", "phan_loai", pb, kq,
                            thanh_vien="NV1", random_state=42, test_size=0.2)
print("\nĐã lưu kết quả:", duong_dan)
