# NHIỆM VỤ 3: TIỀN XỬ LÝ VÀ FEATURE ENGINEERING

## 1. Mục tiêu
Kiểm tra chất lượng dữ liệu, tạo nhãn phân loại và biến mục tiêu hồi quy, thiết kế đặc trưng mới, xây dựng bước mã hóa – chuẩn hóa và xuất hai bộ dữ liệu sạch tương ứng phiên bản A, B để Nhiệm vụ 4 và 5 sử dụng chung.

Nhiệm vụ 3 chỉ **bổ sung** file mới, không sửa code của Nhiệm vụ 1; các hàm `doc_du_lieu_tho`, `chia_train_test`, `danh_gia_phan_loai` và danh sách cột `COT_A`, `COT_HK1`, `COT_DANH_MUC`, `NHAN` được dùng lại nguyên vẹn.

| File | Vai trò |
|---|---|
| `03_code_chung/dac_trung.py` | Hàm kiểm tra dữ liệu, tạo nhãn, tạo đặc trưng, Pipeline mã hóa – chuẩn hóa, đọc dữ liệu sạch |
| `nhiem_vu_3.py` | Chạy toàn bộ Nhiệm vụ 3 và xuất kết quả |
| `02_du_lieu_sach/du_lieu_sach_A.csv`, `du_lieu_sach_B.csv` | Dữ liệu sạch hai phiên bản (kèm nhãn và cột `tap` train/test) |
| `02_du_lieu_sach/danh_sach_dac_trung.json` | Danh sách đặc trưng theo phiên bản và cách xử lý từng cột |
| `02_du_lieu_sach/dac_trung_tham_khao_hk2.csv` | Đặc trưng dùng học kỳ 2 – chỉ để phân tích, không dùng làm đầu vào A/B |
| `02_du_lieu_sach/kiem_tra_du_lieu_NV3.json` | Kết quả kiểm tra chất lượng dữ liệu |

Chạy lại: `python nhiem_vu_3.py` (macOS/Linux: `python3 nhiem_vu_3.py`).

## 2. Kiểm tra chất lượng dữ liệu

| Hạng mục kiểm tra | Kết quả |
|---|---|
| Số dòng × số cột | 4.424 × 37 (36 thuộc tính + `Target`) |
| Giá trị thiếu | 0 |
| Dòng trùng lặp (kể cả khi bỏ `Target`) | 0 |
| Giá trị ngoài miền hợp lệ (điểm đầu vào 0–200, tuổi 15–80, điểm học kỳ 0–20) | 0 |
| Số môn đạt > số môn đăng ký, số môn đạt > số lần đánh giá | 0 (cả hai học kỳ) |
| Mâu thuẫn giữa điểm và số môn đạt | 0 – điểm = 0 khi và chỉ khi không đạt môn nào |
| Tên cột lỗi | Cột `Daytime/evening attendance` có ký tự tab ở cuối – đã được hàm `doc_du_lieu_tho` của NV1 chuẩn hóa |

**Ngoại lai (quy tắc IQR):** điểm học vấn trước đó 179 mẫu, điểm đầu vào 86 mẫu, tuổi nhập học 441 mẫu (tuổi 17–70). Đây là giá trị thật (sinh viên lớn tuổi, điểm đầu vào cao/thấp) nên **giữ lại**, không loại bỏ; StandardScaler và các mô hình cây xử lý được.

**Điểm học kỳ bằng 0:** cột điểm học kỳ là **trung bình các môn đã đạt**, nên điểm = 0 nghĩa là *không có điểm* chứ không phải điểm thật:

| | Học kỳ 1 | Học kỳ 2 |
|---|---|---|
| Điểm = 0 | 718 | 870 |
| – Không đăng ký môn nào | 180 | 180 |
| – Có đăng ký nhưng không đạt môn nào | 538 | 690 |
| Điểm nhỏ nhất khi > 0 | 9,8 | 10,0 |

Trong 870 sinh viên có điểm HK2 = 0 thì 727 là Dropout. Vì vậy biến mục tiêu hồi quy được xử lý riêng (mục 3).

**Nhóm danh mục hiếm** (< 10 mẫu): quốc tịch 16 nhóm, nghề nghiệp của cha 32 nhóm, của mẹ 18 nhóm, trình độ của cha 22, của mẹ 19… Các nhóm này được gộp thành một nhóm “hiếm” khi one-hot (`min_frequency=10`) để tránh tạo quá nhiều cột gần như toàn 0.

## 3. Nhãn phân loại và biến mục tiêu hồi quy

| Cột | Ý nghĩa | Phân bố |
|---|---|---|
| `nhan_3_lop` | 0 Dropout, 1 Enrolled, 2 Graduate (theo `NHAN` của NV1) | 1.421 / 794 / 2.209 (32,1% / 17,9% / 49,9%) |
| `nhan_2_lop` | 1 Dropout, 0 không Dropout | 1.421 / 3.003 |
| `diem_hk2` | Điểm trung bình học kỳ 2 (thang 0–20) – mục tiêu hồi quy | – |
| `co_diem_hk2` | 1 nếu đạt ít nhất 1 môn ở HK2 (điểm HK2 > 0) | 3.554 sinh viên |

- **3 lớp hay 2 lớp:** dữ liệu xuất sẵn cả hai nhãn. Đề xuất dùng **3 lớp làm bài toán chính** (đúng yêu cầu đề tài) và báo cáo thêm **2 lớp** (Dropout / không Dropout) cho mục đích cảnh báo bỏ học, vì lớp Enrolled là sinh viên chưa kết thúc khóa học nên ranh giới với hai lớp còn lại không rõ (Recall lớp Enrolled của baseline chỉ khoảng 0,47–0,57). Nhóm cần thống nhất và ghi lý do vào báo cáo chung.
- **Biến mục tiêu hồi quy:** chỉ dùng các dòng `co_diem_hk2 = 1` (3.554 sinh viên; Train 2.834 / Test 720). Trên tập này điểm HK2 có trung bình 12,73, độ lệch chuẩn 1,38, nằm trong khoảng 10,0–18,57. Nếu giữ cả các dòng điểm 0, mô hình hồi quy phải đồng thời học “có bỏ học hay không” và “được bao nhiêu điểm”, sai số sẽ bị chi phối bởi các điểm 0 không thật.

## 4. Mã hóa và chuẩn hóa

Hàm `tao_tien_xu_ly_nv3(X)` tạo `ColumnTransformer` theo kiểu của từng cột; hàm được đặt trong Pipeline nên **chỉ học tham số trên tập Train**. Dữ liệu xuất ra được giữ ở dạng gốc (chưa chuẩn hóa) để tránh rò rỉ dữ liệu.

| Nhóm | Cột | Cách xử lý |
|---|---|---|
| Danh mục nhiều giá trị (9) | Marital status, Application mode, Course, Previous qualification, Nacionality, Mother's/Father's qualification, Mother's/Father's occupation | One-Hot Encoding, gộp nhóm < 10 mẫu, bỏ qua giá trị lạ khi dự đoán |
| Nhị phân 0/1 (5; B thêm 2) | Daytime/evening attendance, Displaced, Educational special needs, Gender, International (+ `khong_dang_ky_hk1`, `khong_dat_mon_nao_hk1`) | Giữ nguyên 0/1 |
| Số (A: 7; B: 16) | Application order, Previous qualification (grade), Admission grade, Age at enrollment, Unemployment rate, Inflation rate, GDP (+ 6 cột HK1 và 3 đặc trưng tỷ lệ/số môn ở B) | Điền trung vị (nếu thiếu) + StandardScaler |

So với `tao_tien_xu_ly` của NV1 (vẫn giữ nguyên để dùng nếu cần), bản NV3 có ba điều chỉnh: (1) `Application order` là **thứ tự nguyện vọng** (0–9) nên được xử lý như biến số thay vì one-hot; (2) các biến nhị phân giữ nguyên 0/1 thay vì tách thành 2 cột one-hot; (3) gộp nhóm hiếm. Sau mã hóa, phiên bản A có **117 đặc trưng**, phiên bản B có **128 đặc trưng**.

## 5. Feature engineering

### 5.1. Đặc trưng mới từ học kỳ 1 (dùng trong phiên bản B)

| Đặc trưng | Công thức | Dropout | Enrolled | Graduate |
|---|---|---|---|---|
| `ty_le_dat_hk1` | số môn đạt / số môn đăng ký (0 nếu không đăng ký) | 0,38 | 0,69 | 0,90 |
| `so_mon_khong_dat_hk1` | số môn đăng ký − số môn đạt | 3,27 | 1,65 | 0,44 |
| `ty_le_dat_tren_danh_gia_hk1` | số môn đạt / số lần đánh giá | – | – | – |
| `khong_dang_ky_hk1` | 1 nếu không đăng ký môn nào ở HK1 | – | – | – |
| `khong_dat_mon_nao_hk1` | 1 nếu có đăng ký nhưng không đạt môn nào | 0,35 | 0,05 | 0,00 |

(Bảng ghi giá trị trung bình theo lớp.) Các đặc trưng này tách biệt rõ ba lớp: sinh viên Dropout trung bình chỉ đạt 38% số môn đăng ký ở HK1 và 35% không đạt môn nào, trong khi Graduate đạt 90%.

### 5.2. Đặc trưng dùng học kỳ 2 – chỉ để tham khảo

Phân công ban đầu có nêu “chênh lệch điểm HK2 so với HK1” và “tổng hợp điểm hai học kỳ”. Các đặc trưng này **đã được tạo** (`ty_le_dat_hk2`, `so_mon_khong_dat_hk2`, `xu_huong_diem`, `diem_tb_hai_hoc_ky`, `tong_mon_dat_hai_hoc_ky`) nhưng lưu riêng trong `dac_trung_tham_khao_hk2.csv` và **không đưa vào phiên bản A hoặc B**, vì:

- Phiên bản B mô phỏng thời điểm **sau học kỳ 1** (theo quy ước của NV1), lúc này chưa có dữ liệu HK2.
- Biến mục tiêu hồi quy là điểm HK2; dùng `xu_huong_diem` (= điểm HK2 − điểm HK1) hay `diem_tb_hai_hoc_ky` làm đầu vào là **rò rỉ trực tiếp đáp án**.

Các đặc trưng này dùng được cho EDA (NV2) hoặc nếu nhóm muốn thêm một phiên bản so sánh “sau hai học kỳ” cho riêng bài toán phân loại. Ví dụ: `xu_huong_diem` (tính trên 3.512 sinh viên có điểm cả hai kỳ) có trung bình ≈ 0 và độ lệch chuẩn 1,09.

## 6. Hai phiên bản dữ liệu sạch

| | Phiên bản A – lúc nhập học | Phiên bản B – sau học kỳ 1 |
|---|---|---|
| Đầu vào | 21 cột của `COT_A` | 21 cột A + 6 cột HK1 + 5 đặc trưng mới HK1 = 32 cột |
| Sau mã hóa | 117 đặc trưng | 128 đặc trưng |
| Không chứa | `Target`, mọi cột HK1, HK2 | `Target`, mọi cột HK2 |
| Cột đi kèm | `ma_sv`, `nhan_3_lop`, `nhan_2_lop`, `diem_hk2`, `co_diem_hk2`, `Target`, `tap` | như A |

Cột `tap` ghi sẵn `train`/`test` theo **đúng cách chia của NV1** (`chia_train_test`, 80/20, phân tầng theo nhãn 3 lớp, `random_state=42`; Train 3.539 / Test 885). Đã kiểm tra: tập Test trong file trùng khớp hoàn toàn với tập Test khi chạy `chay_thu_A.py`, nên kết quả của NV4, NV5 so sánh được với baseline của NV1.

## 7. Hướng dẫn dùng cho Nhiệm vụ 4, 5

```python
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_code_chung"))
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from dac_trung import doc_du_lieu_sach, tao_tien_xu_ly_nv3
from ham_chung import danh_gia_phan_loai, ghi_ket_qua

X, y, tap = doc_du_lieu_sach("B")                  # hoặc "A"
tr, te = tap == "train", tap == "test"

# Phân loại 3 lớp
model = Pipeline([("tien_xu_ly", tao_tien_xu_ly_nv3(X[tr])),
                  ("mo_hinh", LogisticRegression(max_iter=3000, class_weight="balanced"))])
model.fit(X[tr], y.loc[tr, "nhan_3_lop"])
kq = danh_gia_phan_loai(model, X[te], y.loc[te, "nhan_3_lop"])

# Hồi quy điểm HK2: chỉ dùng sinh viên có điểm HK2 > 0
co_diem = y["co_diem_hk2"] == 1
X_tr, y_tr = X[tr & co_diem], y.loc[tr & co_diem, "diem_hk2"]
X_te, y_te = X[te & co_diem], y.loc[te & co_diem, "diem_hk2"]
```

## 8. Chạy thử trên dữ liệu sạch

Để kiểm tra dữ liệu sạch dùng được, script chạy lại Logistic Regression (`class_weight="balanced"`) với Pipeline của NV3. Đây **không phải kết quả của NV4**, chỉ để đối chiếu với baseline NV1:

| Phiên bản | F1 macro | Recall Dropout | ROC-AUC (OvR) |
|---|---|---|---|
| A – NV1 (`tao_tien_xu_ly`) | 0,514 | 0,528 | 0,702 |
| A – NV3 (`tao_tien_xu_ly_nv3`) | 0,506 | 0,535 | 0,704 |
| B – NV1 (21 + 6 cột HK1) | 0,651 | 0,637 | 0,841 |
| B – NV3 (+ 5 đặc trưng HK1) | 0,659 | 0,644 | 0,848 |

Ở phiên bản B, các đặc trưng mới giúp cải thiện nhẹ cả ba chỉ số. Phiên bản A gần như không đổi (chỉ khác cách mã hóa), đúng như kỳ vọng.

## 9. Hạn chế và lưu ý cho nhóm
- Ba cột `Debtor`, `Tuition fees up to date`, `Scholarship holder` vẫn **chưa được đưa vào** A/B theo quy ước của NV1 (chưa rõ thời điểm ghi nhận). Đây là các yếu tố dự báo rất mạnh (sinh viên chưa đóng học phí đúng hạn có 87% là Dropout), nên nhóm cần thống nhất mốc dự đoán; nếu đưa vào phiên bản B chỉ cần thêm tên cột vào `lay_cot_nv3("B")`.
- Phiên bản B trong file phân công ghi “thêm kết quả học kỳ 1 và học kỳ 2”, còn code NV1 và NV3 dùng **chỉ học kỳ 1**; cần sửa lại file phân công cho thống nhất.
- Dữ liệu là sinh viên đại học tại Bồ Đào Nha, không phải sinh viên Việt Nam.
