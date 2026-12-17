"""Nhóm trưởng chạy file này để tổng hợp kết quả của các thành viên."""
import os
import sys
import pandas as pd

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, "03_code_chung"))

from ham_chung import gop_ket_qua

df = gop_ket_qua()
os.makedirs(os.path.join(GOC, "05_ket_qua"), exist_ok=True)
duong_dan = os.path.join(GOC, "05_ket_qua", "tong_hop_tat_ca.csv")
df.to_csv(duong_dan, index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("Đã lưu:", duong_dan)

# Báo cáo so sánh cùng một tập Test cho baseline và các mô hình NV4/NV5.
bao_cao = ["# SO SÁNH MÔ HÌNH TRÊN HAI PHIÊN BẢN A/B", "",
           "Bảng dưới lấy từ kết quả Test đã gộp. Mô hình phân loại được xếp theo F1 macro (nhãn gán theo lớp có xác suất cao nhất); hồi quy được xếp theo RMSE thấp nhất. Việc xếp hạng này chỉ mô tả lần chia hiện tại, không khẳng định ưu thế thống kê.", "",
           "Lưu ý: dòng NV1 là baseline kiểm tra bộ khung, dùng tiền xử lý của NV1 (`tien_xu_ly.py`: one-hot cả `Application order` và biến nhị phân, không gộp nhóm hiếm, B không có 5 đặc trưng HK1). Các dòng NV4, NV5 dùng tiền xử lý NV3; so sánh mô hình nên dựa trên NV4 và NV5.", ""]
for task, metric, ascending, title in [
    ("phan_loai", "f1_macro", False, "Phân loại (F1 macro cao hơn tốt hơn)"),
    ("hoi_quy", "rmse", True, "Hồi quy (RMSE thấp hơn tốt hơn)"),
]:
    bao_cao += [f"## {title}", "", "| Phiên bản | Thành viên | Mô hình | Chỉ số chính | Recall Dropout |", "|---|---|---|---:|---:|"]
    for version in ("A", "B"):
        sub = df[(df["task"] == task) & (df["version"].astype(str).str.upper() == version)].copy()
        sub = sub.dropna(subset=[metric]).sort_values(metric, ascending=ascending)
        for _, row in sub.iterrows():
            score = f"{float(row[metric]):.3f}"
            recall = "—" if pd.isna(row.get("recall_dropout")) else f"{float(row['recall_dropout']):.3f}"
            ten = row["model"] + (" (tiền xử lý NV1)" if row["member"] == "NV1" else "")
            bao_cao.append(f"| {version} | {row['member']} | {ten} | {score} | {recall} |")
    bao_cao.append("")

bao_cao += ["## Kết luận sử dụng", "",
            "Chênh lệch F1 macro giữa các mô hình mạnh chỉ khoảng 1 điểm phần trăm. Việc chọn mô hình triển khai được thực hiện ở `nhiem_vu_6_danh_gia_bo_sung.py` (báo cáo `06_bao_cao/BAO_CAO_DANH_GIA_BO_SUNG.md`): chọn ngưỡng cảnh báo Dropout bằng kiểm định chéo trên Train, so sánh bằng khoảng tin cậy bootstrap. Kết quả: phiên bản A dùng XGBoost, phiên bản B dùng Logistic Regression; hồi quy dùng XGBoost cho cả hai phiên bản. Không nên dùng Accuracy riêng lẻ do nhãn phân loại mất cân bằng. Phiên bản A cho cảnh báo sớm; B có thêm HK1 nên chỉ sử dụng sau khi đã có kết quả HK1.", "",
            "Ứng dụng minh họa nằm ở `app.py`; chạy bằng `streamlit run app.py`. Dữ liệu thuộc sinh viên Bồ Đào Nha, nên cần đánh giá lại trước khi áp dụng cho sinh viên Việt Nam.", ""]
report_path = os.path.join(GOC, "06_bao_cao", "SO_SANH_MO_HINH.md")
os.makedirs(os.path.dirname(report_path), exist_ok=True)
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(bao_cao))
print("Đã tạo báo cáo so sánh:", report_path)
