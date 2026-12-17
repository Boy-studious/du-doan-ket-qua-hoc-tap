"""
NHIỆM VỤ 3 – Tiền xử lý và Feature engineering (module dùng chung).

File này chỉ BỔ SUNG, không sửa các file của Nhiệm vụ 1:
- Dùng lại doc_du_lieu_tho, ma_hoa_nhan, chia_train_test (ham_chung.py)
  và COT_A, COT_HK1, COT_DANH_MUC, NHAN (phien_ban_du_lieu.py).

Nguyên tắc chống rò rỉ dữ liệu:
- Phiên bản A: thông tin lúc nhập học.
- Phiên bản B: A + kết quả học kỳ 1 + đặc trưng tạo từ học kỳ 1.
- KHÔNG đưa cột / đặc trưng nào dùng học kỳ 2 vào A hoặc B
  (biến mục tiêu hồi quy là điểm học kỳ 2).
- Dữ liệu xuất ra CHƯA chuẩn hóa / mã hóa: việc mã hóa, chuẩn hóa
  nằm trong Pipeline (tao_tien_xu_ly_nv3) và chỉ fit trên tập Train.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from phien_ban_du_lieu import COT_A, COT_DANH_MUC, COT_HK1, NHAN

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THU_MUC_SACH = os.path.join(GOC, "02_du_lieu_sach")

# ---------------------------------------------------------------------------
# Tên cột gốc dùng để tạo đặc trưng
# ---------------------------------------------------------------------------
HK1 = "Curricular units 1st sem ({})"
HK2 = "Curricular units 2nd sem ({})"

# Biến nhị phân 0/1: giữ nguyên, không one-hot, không chuẩn hóa
COT_NHI_PHAN = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Gender",
    "International",
]

# Biến tài chính (nhị phân 0/1) – KHÔNG nằm trong A/B, chỉ dùng cho thử nghiệm độ nhạy
# ở nhiem_vu_6_danh_gia_bo_sung.py vì chưa rõ thời điểm ghi nhận.
COT_TAI_CHINH = ["Debtor", "Tuition fees up to date", "Scholarship holder"]

# Biến có thứ tự (thứ tự nguyện vọng 0–9): xử lý như biến số
COT_THU_TU = ["Application order"]

# Biến danh mục nhiều giá trị (mã số nhưng không có thứ tự): one-hot
COT_DANH_MUC_NHIEU_GIA_TRI = [
    c for c in COT_DANH_MUC
    if c not in COT_NHI_PHAN + COT_THU_TU
]

# Đặc trưng mới – chỉ dùng học kỳ 1 (được phép đưa vào phiên bản B)
DAC_TRUNG_HK1 = [
    "ty_le_dat_hk1",            # số môn đạt / số môn đăng ký
    "so_mon_khong_dat_hk1",     # số môn đăng ký − số môn đạt
    "ty_le_dat_tren_danh_gia_hk1",  # số môn đạt / số lần đánh giá
    "khong_dang_ky_hk1",        # 1 nếu không đăng ký môn nào ở HK1
    "khong_dat_mon_nao_hk1",    # 1 nếu đăng ký nhưng không đạt môn nào
]

# Đặc trưng dùng học kỳ 2 – CHỈ để phân tích tham khảo, KHÔNG đưa vào A/B
DAC_TRUNG_THAM_KHAO_HK2 = [
    "ty_le_dat_hk2",
    "so_mon_khong_dat_hk2",
    "xu_huong_diem",            # điểm HK2 − điểm HK1 (khi cả hai > 0)
    "diem_tb_hai_hoc_ky",       # trung bình điểm hai học kỳ (bỏ kỳ có điểm 0)
    "tong_mon_dat_hai_hoc_ky",
]

# Cột nhãn / mục tiêu
COT_NHAN_3_LOP = "nhan_3_lop"   # 0 Dropout, 1 Enrolled, 2 Graduate (theo NHAN của NV1)
COT_NHAN_2_LOP = "nhan_2_lop"   # 1 Dropout, 0 không Dropout
COT_DIEM_HK2 = "diem_hk2"       # mục tiêu hồi quy
COT_CO_DIEM_HK2 = "co_diem_hk2" # 1 nếu đạt ≥ 1 môn ở HK2 (điểm HK2 > 0)
COT_ID = "ma_sv"


# ---------------------------------------------------------------------------
# 1. Kiểm tra chất lượng dữ liệu
# ---------------------------------------------------------------------------
def kiem_tra_chat_luong(df):
    """Kiểm tra thiếu, trùng lặp, miền giá trị và tính nhất quán giữa các cột.

    Trả về dict để ghi vào báo cáo (không sửa df).
    """
    kq = {
        "so_dong": int(len(df)),
        "so_cot": int(df.shape[1]),
        "gia_tri_thieu": int(df.isna().sum().sum()),
        "dong_trung_lap": int(df.duplicated().sum()),
        "dong_trung_lap_bo_target": int(df.drop(columns=["Target"]).duplicated().sum()),
    }

    # Miền giá trị hợp lệ theo mô tả của UCI
    mien = {
        "Previous qualification (grade)": (0, 200),
        "Admission grade": (0, 200),
        "Age at enrollment": (15, 80),
        HK1.format("grade"): (0, 20),
        HK2.format("grade"): (0, 20),
    }
    ngoai_mien = {}
    for cot, (lo, hi) in mien.items():
        ngoai_mien[cot] = int(((df[cot] < lo) | (df[cot] > hi)).sum())
    kq["ngoai_mien_gia_tri"] = ngoai_mien

    # Tính nhất quán giữa các cột học phần
    nhat_quan = {}
    for ten, mau in [("hk1", HK1), ("hk2", HK2)]:
        dk = df[mau.format("enrolled")]
        dat = df[mau.format("approved")]
        dg = df[mau.format("evaluations")]
        diem = df[mau.format("grade")]
        nhat_quan[ten] = {
            "so_mon_dat_lon_hon_dang_ky": int((dat > dk).sum()),
            "so_mon_dat_lon_hon_danh_gia": int((dat > dg).sum()),
            "diem_0_nhung_co_mon_dat": int(((diem == 0) & (dat > 0)).sum()),
            "diem_duong_nhung_khong_mon_dat": int(((diem > 0) & (dat == 0)).sum()),
            "khong_dang_ky_mon_nao": int((dk == 0).sum()),
            "dang_ky_nhung_khong_dat_mon_nao": int(((dk > 0) & (dat == 0)).sum()),
            "diem_bang_0": int((diem == 0).sum()),
            "diem_nho_nhat_khi_duong": float(diem[diem > 0].min()),
            "diem_lon_nhat": float(diem.max()),
        }
    kq["nhat_quan_hoc_phan"] = nhat_quan

    # Giá trị ngoại lai theo quy tắc IQR (chỉ thống kê, không loại bỏ)
    ngoai_lai = {}
    for cot in ["Previous qualification (grade)", "Admission grade", "Age at enrollment"]:
        q1, q3 = df[cot].quantile([0.25, 0.75])
        iqr = q3 - q1
        ngoai_lai[cot] = int(((df[cot] < q1 - 1.5 * iqr) | (df[cot] > q3 + 1.5 * iqr)).sum())
    kq["ngoai_lai_iqr"] = ngoai_lai

    # Nhóm danh mục hiếm (< 10 mẫu) – xử lý bằng min_frequency của OneHotEncoder
    kq["so_nhom_hiem_duoi_10_mau"] = {
        c: int((df[c].value_counts() < 10).sum()) for c in COT_DANH_MUC_NHIEU_GIA_TRI
    }
    kq["phan_bo_target"] = df["Target"].value_counts().to_dict()
    return kq


# ---------------------------------------------------------------------------
# 2. Tạo nhãn và biến mục tiêu
# ---------------------------------------------------------------------------
def tao_nhan(df):
    """Tạo nhãn 3 lớp, nhãn 2 lớp và biến mục tiêu hồi quy (điểm HK2)."""
    out = pd.DataFrame(index=df.index)
    out[COT_NHAN_3_LOP] = df["Target"].map(NHAN).astype(int)
    out[COT_NHAN_2_LOP] = (df["Target"] == "Dropout").astype(int)
    out[COT_DIEM_HK2] = df[HK2.format("grade")].astype(float)
    out[COT_CO_DIEM_HK2] = (df[HK2.format("grade")] > 0).astype(int)
    return out


# ---------------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------------
def _chia_an_toan(tu, mau):
    """tu / mau, trả 0 khi mau = 0."""
    tu = tu.astype(float)
    mau = mau.astype(float)
    return np.where(mau > 0, tu / mau.where(mau > 0, 1), 0.0)


def tao_dac_trung_hk1(df):
    """Đặc trưng tạo từ học kỳ 1 – dùng được cho phiên bản B."""
    dk = df[HK1.format("enrolled")]
    dat = df[HK1.format("approved")]
    dg = df[HK1.format("evaluations")]
    out = pd.DataFrame(index=df.index)
    out["ty_le_dat_hk1"] = _chia_an_toan(dat, dk)
    out["so_mon_khong_dat_hk1"] = (dk - dat).clip(lower=0).astype(int)
    out["ty_le_dat_tren_danh_gia_hk1"] = _chia_an_toan(dat, dg)
    out["khong_dang_ky_hk1"] = (dk == 0).astype(int)
    out["khong_dat_mon_nao_hk1"] = ((dk > 0) & (dat == 0)).astype(int)
    return out


def tao_dac_trung_tham_khao_hk2(df):
    """Đặc trưng dùng học kỳ 2 – chỉ để phân tích (EDA, so sánh), không đưa vào A/B.

    Lý do: điểm HK2 là mục tiêu hồi quy; dùng HK2 làm đầu vào là rò rỉ dữ liệu.
    """
    dk2 = df[HK2.format("enrolled")]
    dat2 = df[HK2.format("approved")]
    d1 = df[HK1.format("grade")]
    d2 = df[HK2.format("grade")]
    out = pd.DataFrame(index=df.index)
    out["ty_le_dat_hk2"] = _chia_an_toan(dat2, dk2)
    out["so_mon_khong_dat_hk2"] = (dk2 - dat2).clip(lower=0).astype(int)
    co_ca_hai = (d1 > 0) & (d2 > 0)
    out["xu_huong_diem"] = np.where(co_ca_hai, d2 - d1, np.nan)
    diem = pd.concat([d1, d2], axis=1).where(lambda x: x > 0)
    out["diem_tb_hai_hoc_ky"] = diem.mean(axis=1)  # NaN nếu cả hai kỳ = 0
    out["tong_mon_dat_hai_hoc_ky"] = (df[HK1.format("approved")] + dat2).astype(int)
    return out


# ---------------------------------------------------------------------------
# 4. Danh sách đặc trưng theo phiên bản
# ---------------------------------------------------------------------------
def lay_cot_nv3(phien_ban):
    """Danh sách cột đầu vào X sau Nhiệm vụ 3."""
    phien_ban = phien_ban.upper()
    if phien_ban == "A":
        return COT_A.copy()
    if phien_ban == "B":
        return COT_A + COT_HK1 + DAC_TRUNG_HK1
    raise ValueError("Phiên bản phải là A hoặc B.")


def phan_loai_cot(cac_cot):
    """Chia danh sách cột thành (danh_muc, nhi_phan, so)."""
    danh_muc = [c for c in cac_cot if c in COT_DANH_MUC_NHIEU_GIA_TRI]
    nhi_phan = [c for c in cac_cot if c in COT_NHI_PHAN or c in COT_TAI_CHINH
                or c in ("khong_dang_ky_hk1", "khong_dat_mon_nao_hk1")]
    so = [c for c in cac_cot if c not in danh_muc + nhi_phan]
    return danh_muc, nhi_phan, so


# ---------------------------------------------------------------------------
# 5. Pipeline mã hóa + chuẩn hóa (fit trên Train trong Pipeline của mô hình)
# ---------------------------------------------------------------------------
def tao_tien_xu_ly_nv3(X, min_frequency=10):
    """Mã hóa / chuẩn hóa theo kiểu dữ liệu:

    - Danh mục nhiều giá trị: One-Hot; nhóm < min_frequency mẫu gộp thành 'hiếm'.
    - Nhị phân 0/1: giữ nguyên.
    - Số (gồm Application order và đặc trưng mới): StandardScaler.
    """
    danh_muc, nhi_phan, so = phan_loai_cot(list(X.columns))
    buoc = []
    if so:
        buoc.append(("so", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), so))
    if danh_muc:
        buoc.append(("danh_muc", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=min_frequency)),
        ]), danh_muc))
    if nhi_phan:
        buoc.append(("nhi_phan", "passthrough", nhi_phan))
    return ColumnTransformer(buoc, remainder="drop")


# ---------------------------------------------------------------------------
# 6. Đọc dữ liệu sạch đã xuất (dùng cho Nhiệm vụ 4, 5)
# ---------------------------------------------------------------------------
def doc_du_lieu_sach(phien_ban, thu_muc=THU_MUC_SACH):
    """Trả về (X, nhan_df, chia) của phiên bản A hoặc B.

    - X: các cột đầu vào (chưa chuẩn hóa).
    - nhan_df: nhan_3_lop, nhan_2_lop, diem_hk2, co_diem_hk2.
    - chia: Series 'train' / 'test' (cùng cách chia cho mọi mô hình).
    """
    phien_ban = phien_ban.upper()
    df = pd.read_csv(os.path.join(thu_muc, f"du_lieu_sach_{phien_ban}.csv"))
    with open(os.path.join(thu_muc, "danh_sach_dac_trung.json"), encoding="utf-8") as f:
        ds = json.load(f)
    cot_x = ds["phien_ban"][phien_ban]["dau_vao"]
    cot_nhan = [COT_NHAN_3_LOP, COT_NHAN_2_LOP, COT_DIEM_HK2, COT_CO_DIEM_HK2]
    return df[cot_x], df[cot_nhan], df["tap"]
