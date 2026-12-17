# Hướng dẫn bộ khung ML – Nhóm 13

## 1. Cấu trúc
- `01_du_lieu_tho/data.csv`: dữ liệu UCI gốc, không chỉnh sửa trực tiếp.
- `02_du_lieu_sach/`: dữ liệu trung gian nếu nhóm cần xuất dữ liệu đã kiểm tra.
- `03_code_chung/`: hàm dùng chung, phiên bản A/B, tiền xử lý.
- `04_notebook/`: notebook phân tích.
- `05_ket_qua/`: kết quả CSV.
- `06_bao_cao/`: báo cáo.

## 2. Cài môi trường

Nên dùng Python 3.13; `requirements.txt` ghi đúng phiên bản thư viện đã tạo kết quả.

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Nếu PowerShell chặn kích hoạt: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Thư mục `.venv` gắn với máy và hệ điều hành đã tạo ra nó: không chép sang máy khác và không đưa vào file nộp.

## 3. Chạy toàn bộ dự án
Đặt `data.csv` vào `01_du_lieu_tho/`, sau đó chạy một lệnh:
```bash
python chay_tat_ca.py           # NV1 → NV3 → NV2 → NV4 → NV5 → NV6 → tổng hợp (khoảng 15–25 phút)
python chay_tat_ca.py --nhanh   # chạy thử nhanh để kiểm tra code (NV5, NV6 giảm số lần lặp)
streamlit run app.py
```
Hoặc chạy từng bước theo thứ tự ở các mục dưới. `python chay_thu.py` chỉ kiểm tra bộ khung (Logistic Regression trên A và B), lưu `05_ket_qua/ket_qua_NV1.csv`.

Lưu ý tái lập: XGBoost (`tree_method="hist"`) có thể cho kết quả lệch nhẹ giữa các máy/hệ điều hành dù cùng phiên bản thư viện; các mô hình khác cho kết quả giống hệt.

## 4. Quy ước A/B
- A: 21 thuộc tính nền được khai báo trong `phien_ban_du_lieu.py`.
- B: A + 6 thuộc tính kết quả học kỳ 1.
- Không đưa `Target` vào X.
- Không đưa bất kỳ cột học kỳ 2 nào vào A hoặc B.
- Không mặc định dùng `Debtor`, `Tuition fees up to date`, `Scholarship holder` cho A/B trước khi xác minh thời điểm ghi nhận.
- Nếu dự đoán tại thời điểm khác, nhóm phải ghi rõ mốc dự đoán và điều chỉnh danh sách cột có căn cứ.

## 5. Quy trình thực nghiệm bắt buộc
1. Chọn X theo A hoặc B.
2. Tạo y từ Target.
3. Chia Train/Test 80/20, random_state=42, stratify=y.
4. Tạo Pipeline gồm tiền xử lý và mô hình.
5. Chỉ gọi `fit` trên tập Train. Không fit scaler/encoder trên toàn bộ dữ liệu.
6. Đánh giá một lần trên Test theo cùng bộ chỉ số.
7. Ghi kết quả theo định dạng chung.

## 6. Quy ước kết quả
Mỗi thành viên lưu file `ket_qua_NV1.csv`, `ket_qua_NV2.csv`...
Các cột chung gồm member, model, task, version, random_state, test_size và các metric.
Nhóm trưởng chạy:
```bash
python tong_hop_ket_qua.py
```
File tổng hợp: `05_ket_qua/tong_hop_tat_ca.csv`.

## 7. Lưu ý
- Không ghi đè hoặc sửa `01_du_lieu_tho/data.csv`.
- Không tự ý đổi tên cột Target và các cột đặc trưng.
- Không so sánh kết quả nếu khác cách chia dữ liệu hoặc khác phiên bản đầu vào.
- `chay_thu.py` là baseline kiểm tra bộ khung, không phải kết quả cuối cùng của đồ án.

## 8. Nhiệm vụ 5 – Mô hình nâng cao và yếu tố ảnh hưởng
Cần chạy `python nhiem_vu_3.py` trước (tạo `02_du_lieu_sach/`), và `pip install -r requirements.txt` (có `xgboost`).
```bash
python nhiem_vu_5.py          # chạy đầy đủ (khoảng 10–20 phút)
python nhiem_vu_5.py --nhanh  # chạy thử nhanh để kiểm tra code
python tong_hop_ket_qua.py    # gộp ket_qua_NV5.csv vào tong_hop_tat_ca.csv
```
- Phân loại 3 lớp: Random Forest, SVM, XGBoost. Hồi quy điểm HK2: Random Forest, Gradient Boosting, XGBoost.
- Tối ưu tham số bằng RandomizedSearchCV (CV chỉ trên Train); xử lý mất cân bằng bằng `class_weight` / `sample_weight`.
- Kết quả: `05_ket_qua/ket_qua_NV5.csv`, `NV5_tham_so_tot_nhat.csv`, `NV5_tam_quan_trong_*.csv`, biểu đồ trong `05_ket_qua/hinh/`.
- Nếu chưa cài `xgboost`, code tự dùng HistGradientBoosting và ghi rõ trong cột `thuat_toan_thuc_te`. Hãy cài `xgboost` rồi chạy lại để có kết quả XGBoost thật.
- Báo cáo: `06_bao_cao/BAO_CAO_NHIEM_VU_5.md`.

## 9. Nhiệm vụ 2 và 4 – EDA và mô hình cơ sở
```bash
python nhiem_vu_2_eda.py   # thống kê, biểu đồ và báo cáo NV2
python nhiem_vu_4.py       # Logistic Regression, KNN, Decision Tree, Linear Regression
python tong_hop_ket_qua.py # gộp NV1, NV4, NV5
```
- NV2 xuất `thong_ke_eda_NV2.json`, `phan_bo_nhan_NV2.csv`, biểu đồ `NV2_*.png` và `06_bao_cao/BAO_CAO_NHIEM_VU_2.md`.
- NV4 xuất `05_ket_qua/ket_qua_NV4.csv`, `ket_qua_NV4_cv.csv` (CV chỉ trên Train) và báo cáo `06_bao_cao/BAO_CAO_NHIEM_VU_4.md`.

## 10. Nhiệm vụ 6 – Đánh giá bổ sung và mô hình triển khai
```bash
python nhiem_vu_6_danh_gia_bo_sung.py   # cần chạy NV3, NV4, NV5 trước
```
- Chọn ngưỡng cảnh báo Dropout bằng dự đoán out-of-fold 5-fold trên Train; khoảng tin cậy bootstrap trên Test; thử nghiệm độ nhạy với 3 biến tài chính.
- Chọn mô hình phân loại triển khai cho từng phiên bản (hiện tại: A dùng XGBoost, B dùng Logistic Regression), hồi quy dùng XGBoost.
- Lưu mô hình vào `05_ket_qua/mo_hinh/` (`phan_loai_A/B.joblib`, `hoi_quy_A/B.joblib`, `mo_hinh_trien_khai.json`).
- Báo cáo: `06_bao_cao/BAO_CAO_DANH_GIA_BO_SUNG.md`.

## 11. Ứng dụng Streamlit
```bash
streamlit run app.py
```
Ứng dụng nạp mô hình đã lưu ở NV6 (không huấn luyện lại). Người dùng chọn A hoặc B, nhập thông tin (các mã danh mục hiển thị nhãn theo mô tả UCI, các cột HK1 được kiểm tra ràng buộc), nhận nhãn dự đoán theo ngưỡng cảnh báo, xác suất Dropout, mức nguy cơ, điểm HK2 ước lượng (chỉ khi không dự đoán Dropout) và biểu đồ yếu tố ảnh hưởng của chính mô hình triển khai. Đây là công cụ minh họa, không phải quyết định tự động.

## 12. Mốc dự đoán và giới hạn
- A mô phỏng thời điểm nhập học; B mô phỏng sau HK1. Không dùng thuộc tính HK2 làm đầu vào vì điểm HK2 là mục tiêu hồi quy và dữ liệu kỳ đó xuất hiện sau mốc dự đoán.
- Hồi quy điểm HK2 chỉ áp dụng cho các dòng có điểm HK2 > 0, theo định nghĩa dữ liệu của bộ UCI; điểm dự đoán là điểm có điều kiện (sinh viên còn đạt ít nhất một môn ở HK2).
- Dữ liệu nghiên cứu thuộc sinh viên tại Bồ Đào Nha, không đại diện mặc nhiên cho sinh viên Việt Nam.
