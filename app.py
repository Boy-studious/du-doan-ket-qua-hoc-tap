"""Ứng dụng Streamlit: dự đoán kết quả học tập bằng phiên bản A hoặc B.

Chạy:  streamlit run app.py
Cần chạy nhiem_vu_6_danh_gia_bo_sung.py trước để có mô hình đã lưu trong 05_ket_qua/mo_hinh/.
"""
import json
import os
import sys

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "03_code_chung"))
from dac_trung import DAC_TRUNG_HK1, tao_dac_trung_hk1
from ham_chung import doc_du_lieu_tho
from nhan_hien_thi import nhan_ma
from phien_ban_du_lieu import COT_A, COT_HK1, TEN_NHAN

THU_MUC_MH = os.path.join(ROOT, "05_ket_qua", "mo_hinh")
NGUONG_CAO = 0.60  # từ ngưỡng này trở lên: nguy cơ Cao

st.set_page_config(page_title="Dự đoán kết quả học tập", page_icon="🎓", layout="wide")
st.title("Dự đoán kết quả học tập của sinh viên")
st.caption("Đồ án Machine Learning · UCI ID 697 · dữ liệu nghiên cứu tại Bồ Đào Nha")
st.info("Phiên bản A dùng thông tin lúc nhập học. Phiên bản B dùng thêm kết quả học kỳ 1. "
        "Ứng dụng không sử dụng dữ liệu học kỳ 2 làm đầu vào.")


@st.cache_data(show_spinner=False)
def load_raw():
    return doc_du_lieu_tho()


@st.cache_resource(show_spinner="Đang nạp mô hình…")
def load_models(version):
    with open(os.path.join(THU_MUC_MH, "mo_hinh_trien_khai.json"), encoding="utf-8") as f:
        info = json.load(f)["phien_ban"][version]
    clf = joblib.load(os.path.join(THU_MUC_MH, f"phan_loai_{version}.joblib"))
    reg = joblib.load(os.path.join(THU_MUC_MH, f"hoi_quy_{version}.joblib"))
    return clf, reg, info


if not os.path.exists(os.path.join(THU_MUC_MH, "mo_hinh_trien_khai.json")):
    st.error("Chưa có mô hình đã lưu. Hãy chạy `python nhiem_vu_6_danh_gia_bo_sung.py` trước.")
    st.stop()

raw = load_raw()
version_label = st.radio("Thời điểm dự đoán", ["A — lúc nhập học", "B — sau học kỳ 1"], horizontal=True)
version = "A" if version_label.startswith("A") else "B"
features = COT_A + (COT_HK1 if version == "B" else [])

ten_cot = {
    "Course": "Ngành học", "Application mode": "Hình thức tuyển sinh",
    "Application order": "Thứ tự nguyện vọng (0 = nguyện vọng 1)",
    "Previous qualification": "Trình độ trước khi nhập học", "Previous qualification (grade)": "Điểm học vấn trước đó (0–200)",
    "Admission grade": "Điểm tuyển sinh (0–200)", "Age at enrollment": "Tuổi khi nhập học", "Gender": "Giới tính",
    "Marital status": "Tình trạng hôn nhân", "Nacionality": "Quốc tịch",
    "Mother's qualification": "Trình độ học vấn của mẹ", "Father's qualification": "Trình độ học vấn của cha",
    "Mother's occupation": "Nghề nghiệp của mẹ", "Father's occupation": "Nghề nghiệp của cha",
    "Daytime/evening attendance": "Buổi học", "Displaced": "Sinh viên học xa nhà (displaced)",
    "Educational special needs": "Nhu cầu giáo dục đặc biệt", "International": "Sinh viên quốc tế",
    "Curricular units 1st sem (credited)": "Số môn được công nhận HK1",
    "Curricular units 1st sem (enrolled)": "Số môn đăng ký HK1",
    "Curricular units 1st sem (evaluations)": "Số lần đánh giá HK1",
    "Curricular units 1st sem (approved)": "Số môn đạt HK1",
    "Curricular units 1st sem (grade)": "Điểm trung bình HK1 (0–20, = 0 nếu không đạt môn nào)",
    "Curricular units 1st sem (without evaluations)": "Số môn không được đánh giá HK1",
}
COT_MA = {"Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
          "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation",
          "Gender", "Displaced", "Educational special needs", "International", "Daytime/evening attendance"}
COT_NGUYEN = {"Application order", "Age at enrollment", *[c for c in COT_HK1 if "grade" not in c]}
COT_VI_MO = ["Unemployment rate", "Inflation rate", "GDP"]

st.subheader("Thông tin đầu vào")
st.caption("Các cột mã danh mục hiển thị nhãn theo mô tả của UCI. Các đặc trưng phái sinh từ HK1 được tính tự động.")
entry = {}
cols = st.columns(3)
o = 0
for col in features:
    if col in COT_VI_MO:
        continue
    with cols[o % 3]:
        o += 1
        label = ten_cot.get(col, col)
        if col in COT_MA:
            opts = sorted(int(v) for v in raw[col].unique())
            mac_dinh = int(raw[col].mode()[0])
            entry[col] = st.selectbox(label, opts, index=opts.index(mac_dinh),
                                      format_func=lambda v, c=col: nhan_ma(c, v))
        elif col in COT_NGUYEN:
            entry[col] = st.number_input(label, min_value=int(raw[col].min()), max_value=int(raw[col].max()),
                                         value=int(raw[col].median()), step=1)
        else:
            entry[col] = st.number_input(label, min_value=float(raw[col].min()), max_value=float(raw[col].max()),
                                         value=float(raw[col].median()), step=0.1, format="%.2f")

# Chỉ số kinh tế vĩ mô là giá trị chung của năm nhập học: chọn một bộ có trong dữ liệu
vi_mo = raw[COT_VI_MO].drop_duplicates().sort_values("Unemployment rate").reset_index(drop=True)
chon = st.selectbox("Bối cảnh kinh tế năm nhập học (thất nghiệp % · lạm phát % · GDP %)", vi_mo.index,
                    format_func=lambda i: f"{vi_mo.loc[i, 'Unemployment rate']:.1f} · "
                                          f"{vi_mo.loc[i, 'Inflation rate']:.1f} · {vi_mo.loc[i, 'GDP']:.2f}")
for c in COT_VI_MO:
    entry[c] = float(vi_mo.loc[chon, c])


def kiem_tra_hk1(e):
    """Ràng buộc logic giữa các cột HK1 (dữ liệu gốc không có dòng nào vi phạm)."""
    loi = []
    dk, dat = e["Curricular units 1st sem (enrolled)"], e["Curricular units 1st sem (approved)"]
    dg, diem = e["Curricular units 1st sem (evaluations)"], e["Curricular units 1st sem (grade)"]
    if dat > dk:
        loi.append("Số môn đạt không được lớn hơn số môn đăng ký.")
    if dat > dg:
        loi.append("Số môn đạt không được lớn hơn số lần đánh giá.")
    if dat == 0 and diem > 0:
        loi.append("Không đạt môn nào thì điểm trung bình HK1 phải bằng 0.")
    if dat > 0 and diem < 10:
        loi.append("Có môn đạt thì điểm trung bình HK1 phải từ 10 trở lên (điểm đạt ở thang 0–20).")
    return loi


if st.button("Dự đoán", type="primary"):
    if version == "B":
        loi = kiem_tra_hk1(entry)
        if loi:
            for m in loi:
                st.error(m)
            st.stop()
    classifier, regressor, info = load_models(version)
    t = info["nguong_dropout"]
    sample = pd.DataFrame([entry])
    if version == "B":
        sample = pd.concat([sample, tao_dac_trung_hk1(sample)], axis=1)
    Xsample = sample[features + (DAC_TRUNG_HK1 if version == "B" else [])]
    proba = classifier.predict_proba(Xsample)[0]
    dropout_risk = float(proba[0])
    # Gán nhãn theo ngưỡng cảnh báo đã chọn bằng CV trên Train (NV6)
    prediction = 0 if dropout_risk >= t else (1 if proba[1] >= proba[2] else 2)
    risk = "Cao" if dropout_risk >= NGUONG_CAO else "Trung bình" if dropout_risk >= t else "Thấp"
    left, middle, right = st.columns(3)
    left.metric("Kết quả dự đoán", TEN_NHAN[prediction])
    middle.metric("Xác suất Dropout theo mô hình", f"{dropout_risk:.1%}")
    right.metric("Mức nguy cơ", risk)
    if prediction == 0 and dropout_risk < proba.max():
        st.caption(f"Nhãn Dropout được gán vì P(Dropout) = {dropout_risk:.1%} ≥ ngưỡng cảnh báo {t:.2f}, "
                   "dù lớp khác có xác suất cao hơn: ứng dụng ưu tiên không bỏ sót sinh viên có nguy cơ.")
    if prediction != 0:
        predicted_grade = float(np.clip(regressor.predict(Xsample)[0], 10, 20))
        st.metric("Điểm trung bình HK2 ước lượng (thang 0–20)", f"{predicted_grade:.2f}")
        st.caption("Điểm HK2 được ước lượng với điều kiện sinh viên còn đạt ít nhất một môn ở HK2 "
                   "(mô hình hồi quy chỉ học trên nhóm này).")
    else:
        st.caption("Không hiển thị điểm HK2: mô hình hồi quy chỉ học trên sinh viên còn đạt môn ở HK2, "
                   "trong khi nhiều sinh viên có nguy cơ bỏ học thực tế có điểm HK2 bằng 0.")
    ten_mh = {"XGBoost": "XGBoost", "LogisticRegression": "Logistic Regression"}[info["mo_hinh_phan_loai"]]
    st.caption(f"Phân loại: {ten_mh} (ngưỡng cảnh báo Dropout {t:.2f}); hồi quy: XGBoost. "
               "Mô hình huấn luyện trên tập Train, nạp từ 05_ket_qua/mo_hinh/.")
    df_p = pd.DataFrame({"Lớp": [TEN_NHAN[i] for i in range(len(proba))], "Xác suất": proba})
    st.altair_chart(alt.Chart(df_p).mark_bar().encode(
        x=alt.X("Xác suất:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("Lớp:N", sort=None, title=None)).properties(height=150), use_container_width=True)
    recs = []
    if risk == "Cao":
        recs.append("Ưu tiên cố vấn học tập liên hệ sớm và cùng sinh viên lập kế hoạch hỗ trợ.")
    elif risk == "Trung bình":
        recs.append("Theo dõi tiến độ thường xuyên và kiểm tra các môn có nguy cơ không đạt.")
    else:
        recs.append("Duy trì tiến độ học tập và tiếp tục theo dõi định kỳ.")
    if version == "B" and entry["Curricular units 1st sem (enrolled)"] > 0:
        ratio = entry["Curricular units 1st sem (approved)"] / entry["Curricular units 1st sem (enrolled)"]
        if ratio < 0.6:
            recs.append("Tỷ lệ môn đạt HK1 còn thấp; nên rà soát môn học cần học bù và nguồn hỗ trợ phù hợp.")
    st.subheader("Gợi ý hỗ trợ")
    for item in recs:
        st.write("• " + item)
    st.warning(f"Đây là công cụ minh họa học thuật, không phải quyết định tự động về sinh viên. "
               f"Mức nguy cơ: Thấp khi P(Dropout) < {t:.2f} (ngưỡng cảnh báo chọn bằng kiểm định chéo), "
               f"Trung bình từ {t:.2f} đến dưới {NGUONG_CAO:.2f}, Cao từ {NGUONG_CAO:.2f}.")

st.divider()
st.subheader("Các nhóm thông tin mô hình dựa vào khi dự đoán")
importance_path = os.path.join(ROOT, "05_ket_qua", "NV6_tam_quan_trong_nhom_trien_khai.csv")
if os.path.exists(importance_path):
    imp = pd.read_csv(importance_path)
    imp = imp[imp["version"] == version]
    if not imp.empty:
        metric = "f1_macro_giam_mean"
        ten_mh = {"XGBoost": "XGBoost", "LogisticRegression": "Logistic Regression"}[imp["model"].iloc[0]]
        st.altair_chart(alt.Chart(imp).mark_bar().encode(
            x=alt.X(f"{metric}:Q", title="Mức giảm F1 macro khi xáo trộn cả nhóm"),
            y=alt.Y("nhom:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320))).properties(height=230),
            use_container_width=True)
        st.caption(f"Permutation importance theo nhóm của mô hình triển khai ({ten_mh}) trên tập kiểm tra; "
                   "mức giảm F1 macro cho biết mô hình dựa vào nhóm đặc trưng đó đến đâu, không chứng minh quan hệ nhân quả.")
else:
    st.caption("Chạy nhiem_vu_6_danh_gia_bo_sung.py để tạo bảng phân tích yếu tố.")
