"""Nhiệm vụ 2: EDA tái lập, xuất thống kê và biểu đồ từ data.csv."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "03_code_chung"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ham_chung import doc_du_lieu_tho
from nhan_hien_thi import BANG_NHAN, NGANH_HOC

OUT = os.path.join(ROOT, "05_ket_qua")
IMG = os.path.join(OUT, "hinh")
os.makedirs(IMG, exist_ok=True)
df = doc_du_lieu_tho()
target_counts = df["Target"].value_counts().reindex(["Dropout", "Enrolled", "Graduate"])
target_share = (target_counts / len(df) * 100).round(2)
grade_cols = ["Curricular units 1st sem (grade)", "Curricular units 2nd sem (grade)"]
approved_cols = ["Curricular units 1st sem (approved)", "Curricular units 2nd sem (approved)"]
numeric = df.select_dtypes(include=np.number)
factor_cols = ["Gender", "Scholarship holder", "Tuition fees up to date", "Debtor"]
factor_rates = {}
for col in factor_cols:
    factor_rates[col] = {str(k): {"n": int(len(g)), "dropout_rate": round(float((g["Target"] == "Dropout").mean()), 4)}
                         for k, g in df.groupby(col, dropna=False)}
corr_cols = ["Age at enrollment", "Admission grade", "Previous qualification (grade)",
             *approved_cols, *grade_cols, "Unemployment rate", "Inflation rate", "GDP"]
summary = {
    "so_dong": int(df.shape[0]), "so_cot_tong": int(df.shape[1]),
    "so_thuoc_tinh": int(df.shape[1] - 1),
    "thieu_tong": int(df.isna().sum().sum()),
    "dong_trung_lap": int(df.duplicated().sum()),
    "phan_bo_target": {str(k): {"so_luong": int(target_counts[k]), "phan_tram": float(target_share[k])}
                       for k in target_counts.index},
    "diem_hk1_tren_0": int((df[grade_cols[0]] > 0).sum()),
    "diem_hk2_tren_0": int((df[grade_cols[1]] > 0).sum()),
    "tuoi_nhap_hoc": {"trung_vi": float(df["Age at enrollment"].median()),
                       "min": int(df["Age at enrollment"].min()), "max": int(df["Age at enrollment"].max())},
    "top_nganh_theo_so_luong": {str(k): int(v) for k, v in df["Course"].value_counts().head(10).items()},
    "ty_le_dropout_theo_nhom": factor_rates,
    "tuong_quan_so_lien_tuc": df[corr_cols].corr().round(3).to_dict(),
    "ghi_chu": "Các điểm học kỳ bằng 0 phản ánh không có môn đạt/không có điểm, không phải điểm trung bình bằng 0."
}
with open(os.path.join(OUT, "thong_ke_eda_NV2.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
pd.DataFrame({"so_luong": target_counts, "phan_tram": target_share}).to_csv(
    os.path.join(OUT, "phan_bo_nhan_NV2.csv"), encoding="utf-8-sig")

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(x=target_counts.index, y=target_counts.values, hue=target_counts.index,
            palette="Set2", legend=False, ax=ax)
ax.set(title="Phân bố nhãn kết quả học tập", xlabel="Nhãn", ylabel="Số sinh viên")
fig.tight_layout(); fig.savefig(os.path.join(IMG, "NV2_phan_bo_nhan.png"), dpi=160); plt.close(fig)

plot_data = df.melt(id_vars="Target", value_vars=grade_cols, var_name="hoc_ky", value_name="diem")
plot_data["hoc_ky"] = plot_data["hoc_ky"].map({grade_cols[0]: "Học kỳ 1", grade_cols[1]: "Học kỳ 2"})
plot_data = plot_data[plot_data["diem"] > 0]
fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=plot_data, x="Target", y="diem", hue="hoc_ky", showfliers=False, ax=ax)
ax.set(title="Phân phối điểm học kỳ theo nhãn (chỉ các điểm > 0)", xlabel="Nhãn", ylabel="Điểm trung bình")
fig.tight_layout(); fig.savefig(os.path.join(IMG, "NV2_diem_theo_nhan.png"), dpi=160); plt.close(fig)

course = df.groupby("Course")["Target"].agg(ty_le=lambda s: (s == "Dropout").mean(), n="size").sort_values("ty_le")
course.index = [f"{NGANH_HOC.get(int(k), k)} (n={n})" for k, n in zip(course.index, course["n"])]
fig, ax = plt.subplots(figsize=(10, 6))
course["ty_le"].plot.barh(ax=ax, color="#d97757", label="Tỷ lệ Dropout của ngành")
ax.axvline((df["Target"] == "Dropout").mean(), color="#444444", ls="--", lw=1, label="Tỷ lệ chung")
ax.legend(loc="lower right")
ax.set(title="Tỷ lệ Dropout theo ngành (17 ngành)", xlabel="Tỷ lệ Dropout", ylabel="")
fig.tight_layout(); fig.savefig(os.path.join(IMG, "NV2_dropout_theo_nganh.png"), dpi=160); plt.close(fig)

age_data = df.assign(nhom_tuoi=pd.cut(df["Age at enrollment"], [14, 19, 24, 29, 39, 80],
                                      labels=["15–19", "20–24", "25–29", "30–39", "40+"]))
age_rates = age_data.groupby("nhom_tuoi", observed=False)["Target"].apply(lambda s: (s == "Dropout").mean())
fig, ax = plt.subplots(figsize=(8, 4))
age_rates.plot.bar(ax=ax, color="#4c78a8")
ax.set(title="Tỷ lệ Dropout theo nhóm tuổi nhập học", xlabel="Nhóm tuổi", ylabel="Tỷ lệ Dropout")
fig.tight_layout(); fig.savefig(os.path.join(IMG, "NV2_dropout_theo_tuoi.png"), dpi=160); plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, col in zip(axes.flat, factor_cols):
    rate = df.groupby(col, dropna=False)["Target"].apply(lambda s: (s == "Dropout").mean())
    rate.index = [BANG_NHAN[col].get(int(k), k) for k in rate.index]
    rate.plot.bar(ax=ax, color="#72b7b2", rot=0)
    for i, v in enumerate(rate.values):
        ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=9)
    ax.set_title({"Gender": "Giới tính", "Scholarship holder": "Có học bổng",
                  "Tuition fees up to date": "Đóng học phí đúng hạn", "Debtor": "Đang nợ học phí"}[col])
    ax.set_ylabel("Tỷ lệ Dropout")
    ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig(os.path.join(IMG, "NV2_dropout_theo_nhom_nhan_khau.png"), dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 9))
cols = ["Age at enrollment", "Admission grade", "Previous qualification (grade)",
        "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
        "Unemployment rate", "Inflation rate", "GDP"]
sns.heatmap(df[cols].corr(), cmap="vlag", center=0, annot=True, fmt=".2f", ax=ax)
ax.set_title("Tương quan giữa các biến số tiêu biểu")
fig.tight_layout(); fig.savefig(os.path.join(IMG, "NV2_tuong_quan.png"), dpi=160); plt.close(fig)

report = f'''# NHIỆM VỤ 2: THU THẬP DỮ LIỆU VÀ PHÂN TÍCH KHÁM PHÁ

## Nguồn và cấu trúc

Nhóm sử dụng bộ UCI *Predict Students' Dropout and Academic Success* (ID 697). File `01_du_lieu_tho/data.csv` có **{len(df):,} dòng**, **{df.shape[1]-1} thuộc tính** và nhãn `Target`; CSV được đọc bằng dấu `;`. Mỗi dòng là một sinh viên đại học tại Bồ Đào Nha.

## Kiểm tra và phân bố nhãn

- Thiếu: **{summary['thieu_tong']}** ô; trùng toàn dòng: **{summary['dong_trung_lap']}**.
- Dropout: **{target_counts['Dropout']:,} ({target_share['Dropout']}%)**; Enrolled: **{target_counts['Enrolled']:,} ({target_share['Enrolled']}%)**; Graduate: **{target_counts['Graduate']:,} ({target_share['Graduate']}%)**.
- Nhãn mất cân bằng; vì vậy đánh giá nên xem macro-F1 và Recall Dropout cùng Accuracy.

## Khám phá kết quả học tập và đặc trưng

Điểm học kỳ bằng 0 được giữ nguyên trong dữ liệu nguồn nhưng không xem là điểm trung bình thực: thường là không có môn nào đạt. So sánh phân phối điểm trong biểu đồ chỉ dùng quan sát có điểm > 0. Biểu đồ ngành cho thấy tỷ lệ Dropout khác nhau theo ngành; các nhóm có ít sinh viên cần được diễn giải thận trọng. Tuổi nhập học nằm trong khoảng {summary['tuoi_nhap_hoc']['min']}–{summary['tuoi_nhap_hoc']['max']} (trung vị {summary['tuoi_nhap_hoc']['trung_vi']:.0f}). JSON kèm theo chứa tỷ lệ Dropout theo giới tính (mã 1 = nam, 0 = nữ theo mô tả của UCI), học bổng, tình trạng thanh toán học phí và nợ học phí; đây là mô tả đơn biến, không điều chỉnh các yếu tố khác.

## Sản phẩm EDA

- `05_ket_qua/thong_ke_eda_NV2.json`: thống kê cấu trúc, thiếu/trùng, phân bố nhãn, tuổi, ngành và tương quan.
- `05_ket_qua/phan_bo_nhan_NV2.csv`: bảng phân bố nhãn.
- `05_ket_qua/hinh/NV2_*.png`: phân bố nhãn, điểm theo nhãn, tỷ lệ Dropout theo ngành/tuổi/các yếu tố nhân khẩu học và heatmap tương quan.

Tương quan chỉ phản ánh liên hệ thống kê, không chứng minh quan hệ nhân quả. Bộ dữ liệu là của Bồ Đào Nha, nên kết luận không mặc nhiên đại diện cho sinh viên Việt Nam.
'''
with open(os.path.join(ROOT, "06_bao_cao", "BAO_CAO_NHIEM_VU_2.md"), "w", encoding="utf-8") as f:
    f.write(report)
print("Đã xuất thống kê EDA, biểu đồ và báo cáo NV2.")
