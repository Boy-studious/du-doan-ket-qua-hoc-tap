"""
NHIỆM VỤ 3 – Tiền xử lý và Feature engineering.

Chạy:  python nhiem_vu_3.py   (macOS / Linux: python3 nhiem_vu_3.py)

Đầu ra (thư mục 02_du_lieu_sach/):
- du_lieu_sach_A.csv, du_lieu_sach_B.csv : đầu vào + nhãn + cột 'tap' (train/test)
- danh_sach_dac_trung.json               : danh sách cột theo phiên bản và kiểu xử lý
- dac_trung_tham_khao_hk2.csv            : đặc trưng dùng HK2 (chỉ để phân tích)
- kiem_tra_du_lieu_NV3.json              : kết quả kiểm tra chất lượng dữ liệu
"""
import json
import os
import sys

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, "03_code_chung"))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ham_chung import chia_train_test, danh_gia_phan_loai, doc_du_lieu_tho
from dac_trung import (COT_CO_DIEM_HK2, COT_DIEM_HK2, COT_ID, COT_NHAN_2_LOP, COT_NHAN_3_LOP,
                       DAC_TRUNG_HK1, DAC_TRUNG_THAM_KHAO_HK2, THU_MUC_SACH, doc_du_lieu_sach,
                       kiem_tra_chat_luong, lay_cot_nv3, phan_loai_cot, tao_dac_trung_hk1,
                       tao_dac_trung_tham_khao_hk2, tao_nhan, tao_tien_xu_ly_nv3)

os.makedirs(THU_MUC_SACH, exist_ok=True)

# ---------------------------------------------------------------- 1. Đọc + kiểm tra
df = doc_du_lieu_tho()
kiem_tra = kiem_tra_chat_luong(df)
with open(os.path.join(THU_MUC_SACH, "kiem_tra_du_lieu_NV3.json"), "w", encoding="utf-8") as f:
    json.dump(kiem_tra, f, ensure_ascii=False, indent=2)
print("1. KIỂM TRA DỮ LIỆU")
print(f"   {kiem_tra['so_dong']} dòng, {kiem_tra['so_cot']} cột | thiếu: {kiem_tra['gia_tri_thieu']} | "
      f"trùng lặp: {kiem_tra['dong_trung_lap']}")
print("   Ngoài miền giá trị:", kiem_tra["ngoai_mien_gia_tri"])
for hk, v in kiem_tra["nhat_quan_hoc_phan"].items():
    print(f"   {hk}: điểm = 0: {v['diem_bang_0']} | không đăng ký: {v['khong_dang_ky_mon_nao']} | "
          f"đăng ký nhưng không đạt môn nào: {v['dang_ky_nhung_khong_dat_mon_nao']} | "
          f"mâu thuẫn điểm/môn đạt: {v['diem_0_nhung_co_mon_dat'] + v['diem_duong_nhung_khong_mon_dat']}")
print("   Ngoại lai IQR (giữ lại):", kiem_tra["ngoai_lai_iqr"])

# ---------------------------------------------------------------- 2. Nhãn + đặc trưng
nhan = tao_nhan(df)
dt_hk1 = tao_dac_trung_hk1(df)
dt_hk2 = tao_dac_trung_tham_khao_hk2(df)
du_lieu = pd.concat([df, dt_hk1], axis=1)

# Cùng một cách chia cho mọi mô hình: dùng hàm của NV1, phân tầng theo nhãn 3 lớp
idx = pd.Series(range(len(df)), index=df.index)
idx_train, idx_test, _, _ = chia_train_test(idx, nhan[COT_NHAN_3_LOP])
tap = pd.Series("train", index=df.index)
tap.loc[idx_test.index] = "test"

print("\n2. NHÃN VÀ CHIA DỮ LIỆU")
print("   Nhãn 3 lớp:", df["Target"].value_counts().to_dict())
print(f"   Nhãn 2 lớp: Dropout = {nhan[COT_NHAN_2_LOP].sum()}, không Dropout = {(1 - nhan[COT_NHAN_2_LOP]).sum()}")
print(f"   Điểm HK2 > 0: {nhan[COT_CO_DIEM_HK2].sum()} sinh viên (dùng cho hồi quy)")
print(f"   Train {int((tap == 'train').sum())} / Test {int((tap == 'test').sum())}")

# ---------------------------------------------------------------- 3. Xuất dữ liệu sạch A, B
danh_sach = {"ghi_chu": "Dữ liệu chưa chuẩn hóa. Mã hóa/chuẩn hóa bằng tao_tien_xu_ly_nv3() trong Pipeline, chỉ fit trên Train.",
             "nhan": {COT_NHAN_3_LOP: "0 Dropout, 1 Enrolled, 2 Graduate",
                      COT_NHAN_2_LOP: "1 Dropout, 0 không Dropout",
                      COT_DIEM_HK2: "điểm trung bình HK2 (0–20) – mục tiêu hồi quy",
                      COT_CO_DIEM_HK2: "1 nếu đạt ≥ 1 môn HK2; hồi quy chỉ dùng các dòng = 1"},
             "phien_ban": {}}
for pb in ["A", "B"]:
    cot = lay_cot_nv3(pb)
    out = pd.concat([pd.Series(df.index, index=df.index, name=COT_ID), du_lieu[cot], nhan,
                     df["Target"], tap.rename("tap")], axis=1)
    out.to_csv(os.path.join(THU_MUC_SACH, f"du_lieu_sach_{pb}.csv"), index=False, encoding="utf-8")
    danh_muc, nhi_phan, so = phan_loai_cot(cot)
    danh_sach["phien_ban"][pb] = {"so_dau_vao": len(cot), "dau_vao": cot,
                                  "danh_muc_one_hot": danh_muc, "nhi_phan_giu_nguyen": nhi_phan,
                                  "so_chuan_hoa": so}
    print(f"\n3. Đã xuất du_lieu_sach_{pb}.csv: {out.shape[0]} dòng, {len(cot)} đầu vào "
          f"({len(danh_muc)} danh mục, {len(nhi_phan)} nhị phân, {len(so)} số)")
danh_sach["dac_trung_moi_hk1"] = DAC_TRUNG_HK1
danh_sach["dac_trung_tham_khao_hk2_khong_dung_cho_A_B"] = DAC_TRUNG_THAM_KHAO_HK2
with open(os.path.join(THU_MUC_SACH, "danh_sach_dac_trung.json"), "w", encoding="utf-8") as f:
    json.dump(danh_sach, f, ensure_ascii=False, indent=2)

pd.concat([pd.Series(df.index, index=df.index, name=COT_ID), dt_hk2, nhan, tap.rename("tap")], axis=1) \
  .to_csv(os.path.join(THU_MUC_SACH, "dac_trung_tham_khao_hk2.csv"), index=False, encoding="utf-8")

# ---------------------------------------------------------------- 4. Chạy thử trên dữ liệu sạch
print("\n4. CHẠY THỬ (Logistic Regression, chỉ để kiểm tra dữ liệu sạch dùng được – không phải kết quả NV4)")
for pb in ["A", "B"]:
    X, y, chia = doc_du_lieu_sach(pb)
    tr, te = chia == "train", chia == "test"
    model = Pipeline([("tien_xu_ly", tao_tien_xu_ly_nv3(X[tr])),
                      ("mo_hinh", LogisticRegression(max_iter=3000, class_weight="balanced"))])
    model.fit(X[tr], y.loc[tr, COT_NHAN_3_LOP])
    kq = danh_gia_phan_loai(model, X[te], y.loc[te, COT_NHAN_3_LOP])
    so_dt = model.named_steps["tien_xu_ly"].transform(X[tr].head(1)).shape[1]
    print(f"   {pb}: {X.shape[1]} cột → {so_dt} đặc trưng sau mã hóa | F1 macro {kq['f1_macro']:.3f} | "
          f"Recall Dropout {kq['recall_dropout']:.3f} | ROC-AUC {kq['roc_auc_ovr_macro']:.3f}")
print("\nHoàn tất Nhiệm vụ 3. Dữ liệu sạch nằm trong", THU_MUC_SACH)
