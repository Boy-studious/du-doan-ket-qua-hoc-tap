# NHIỆM VỤ 5: MÔ HÌNH NÂNG CAO VÀ PHÂN TÍCH YẾU TỐ ẢNH HƯỞNG

## 1. Mục tiêu
Huấn luyện các mô hình nâng cao cho hai bài toán: **phân loại 3 lớp** (Dropout / Enrolled / Graduate) bằng Random Forest, SVM, XGBoost và **hồi quy điểm trung bình học kỳ 2** bằng Random Forest, Gradient Boosting, XGBoost; tối ưu tham số, xử lý mất cân bằng lớp, rồi phân tích yếu tố nào ảnh hưởng nhiều nhất đến nguy cơ bỏ học và kết quả học tập, so sánh giữa phiên bản A (chỉ thông tin lúc nhập học) và B (thêm kết quả học kỳ 1).

Nhiệm vụ 5 chỉ **bổ sung** file mới, không sửa code của Nhiệm vụ 1, 3, 4.

| File | Vai trò |
|---|---|
| `03_code_chung/mo_hinh_nang_cao.py` | Định nghĩa mô hình, không gian tham số, tối ưu tham số, feature importance |
| `nhiem_vu_5.py` | Chạy toàn bộ Nhiệm vụ 5 (`--nhanh` để chạy thử) |
| `05_ket_qua/ket_qua_NV5.csv` | Kết quả theo định dạng chung (member, model, task, version, metric…) + điểm CV, tham số tốt nhất |
| `05_ket_qua/NV5_tham_so_tot_nhat.csv` | Tham số tối ưu của từng mô hình |
| `05_ket_qua/NV5_tam_quan_trong_*.csv` | Feature importance theo từng cột và theo nhóm yếu tố |
| `05_ket_qua/hinh/NV5_*.png` | Biểu đồ feature importance |

## 2. Quy trình thực nghiệm
- Dữ liệu: `02_du_lieu_sach/` của Nhiệm vụ 3; dùng đúng cột `tap` (Train 80% / Test 20%, `random_state=42`, stratify) cho mọi mô hình, nên so sánh được với Nhiệm vụ 4.
- Mỗi mô hình là một Pipeline `[tao_tien_xu_ly_nv3 → mô hình]`: one-hot cho biến danh mục dạng mã số, giữ nguyên biến nhị phân, chuẩn hóa biến số; **chỉ fit trên Train**.
- Phiên bản A: 21 cột lúc nhập học; phiên bản B: A + 6 cột học kỳ 1 + 5 đặc trưng tạo từ học kỳ 1. Không cột nào của học kỳ 2 nằm trong đầu vào.
- Hồi quy chỉ dùng sinh viên có điểm HK2 > 0 (Train 2.834 / Test 720), theo quyết định ở Nhiệm vụ 3 (điểm HK2 = 0 nghĩa là không có điểm, không phải điểm thật).
- Đánh giá **một lần** trên Test bằng `danh_gia_phan_loai` / `danh_gia_hoi_quy` của Nhiệm vụ 1, ghi bằng `ghi_ket_qua` (member = NV5).

## 3. Tối ưu tham số và xử lý mất cân bằng lớp
- **Tối ưu tham số:** `RandomizedSearchCV`, 3-fold (phân tầng cho phân loại), chỉ trên tập Train. Điểm tối ưu: macro-F1 (phân loại) và RMSE (hồi quy). Số tổ hợp thử: Random Forest 25, SVM 20, boosting 25–30. Chọn RandomizedSearch thay vì GridSearch vì không gian tham số lớn (hàng trăm tổ hợp) mà ảnh hưởng của từng tham số có tính chất gần nhau.
- **Mất cân bằng lớp** (Dropout 32,1% / Enrolled 17,9% / Graduate 49,9%): Random Forest và SVM dùng `class_weight="balanced"`; XGBoost dùng `sample_weight` cân bằng (`compute_sample_weight("balanced")`). Mục tiêu tối ưu là macro-F1 để không thiên về lớp lớn; kết quả báo cáo thêm Recall lớp Dropout.
- SVM chỉ bật `probability=True` ở bước refit cuối để tính ROC-AUC (tìm tham số bằng SVC thường cho nhanh).

**Tham số tốt nhất (rút gọn; đầy đủ trong `NV5_tham_so_tot_nhat.csv`):**

| Bài toán | Phiên bản | Random Forest | SVM / Gradient Boosting | XGBoost |
|---|---|---|---|---|
| Phân loại | A | 500 cây, max_depth 20, min_samples_leaf 2, max_features log2 | SVM RBF: C = 30, gamma = 0,003 | 500 cây, max_depth 6, lr 0,02, subsample 0,9, colsample 0,5, min_child_weight 3, lambda 5 |
| Phân loại | B | như A | SVM RBF: C = 10, gamma = 0,01 | 500 cây, max_depth 3, lr 0,05, subsample 0,7, colsample 1,0, min_child_weight 3, lambda 10 |
| Hồi quy | A | 200 cây, min_samples_leaf 4, max_features 0,3 | GB: 300 cây, lr 0,02, depth 3, subsample 0,7 | 300 cây, max_depth 3, lr 0,05, subsample 0,9, colsample 0,5, min_child_weight 1, lambda 10 |
| Hồi quy | B | 300 cây, max_depth 12, min_samples_leaf 2, max_features 0,5 | GB: 200 cây, lr 0,02, depth 4, subsample 0,7 | 300 cây, max_depth 4, lr 0,02, subsample 0,7, colsample 1,0, min_child_weight 3, lambda 1 |

> **Về XGBoost:** kết quả trong báo cáo này được chạy bằng thư viện `xgboost` thật (phiên bản 3.4.1: `XGBClassifier`, `XGBRegressor`, `tree_method="hist"`). Cột `thuat_toan_thuc_te` trong `ket_qua_NV5.csv` ghi `XGBClassifier` / `XGBRegressor`.

## 4. Kết quả phân loại 3 lớp (tập Test 885 sinh viên)

| Mô hình | Phiên bản | Accuracy | **F1 macro** | **Recall Dropout** | F1 Dropout | ROC-AUC (OvR) | F1 macro CV (Train) |
|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline NV4, tham chiếu) | A | 0,531 | 0,506 | 0,535 | 0,559 | 0,704 | 0,516 |
| Random Forest | A | 0,550 | 0,511 | 0,546 | 0,535 | 0,716 | 0,524 |
| SVM (RBF) | A | 0,548 | 0,519 | 0,521 | 0,549 | 0,712 | 0,533 |
| XGBoost | A | 0,556 | 0,517 | 0,553 | 0,545 | 0,727 | 0,535 |
| Logistic Regression (baseline NV4, tham chiếu) | B | 0,696 | 0,659 | 0,644 | 0,705 | 0,848 | 0,642 |
| Random Forest | B | 0,694 | 0,637 | 0,620 | 0,676 | 0,850 | 0,658 |
| SVM (RBF) | B | 0,690 | 0,651 | 0,620 | 0,682 | 0,843 | 0,651 |
| XGBoost | B | 0,696 | 0,655 | 0,627 | 0,698 | 0,858 | 0,664 |

Dòng Logistic Regression lấy từ `ket_qua_NV4.csv` (cùng tiền xử lý NV3 và cùng tập Test) để so sánh; cột CV là F1 macro 3-fold trên Train trong `ket_qua_NV4_cv.csv`.

**Nhận xét**
1. **Phiên bản B hơn hẳn A** ở mọi mô hình: macro-F1 tăng từ khoảng 0,51–0,52 lên 0,64–0,66, ROC-AUC từ 0,71–0,73 lên 0,84–0,86. Kết quả học kỳ 1 chứa nhiều thông tin dự báo hơn hẳn thông tin lúc nhập học, nhưng đổi lại là cảnh báo muộn hơn một học kỳ.
2. **Mô hình nâng cao không vượt Logistic Regression.** Ở A, macro-F1 của RF/SVM/XGBoost (0,511–0,519) chỉ nhỉnh hơn LR (0,506); ở B, LR có macro-F1 (0,659) và Recall Dropout (0,644) cao nhất. Chênh lệch chỉ khoảng 0,01–0,02 trên 885 mẫu Test nên **không kết luận mô hình nào “tốt nhất”** từ một lần chia; điểm hơn kém rõ nhất là ROC-AUC của XGBoost ở A (0,727 so với 0,704). Kiểm định bootstrap và chọn ngưỡng cảnh báo được thực hiện ở NV6 (`BAO_CAO_DANH_GIA_BO_SUNG.md`).
3. Trong các mô hình nâng cao, **SVM và XGBoost** dẫn đầu nhưng hơn kém nhau chưa đến 0,005 macro-F1 (A: SVM 0,519, XGBoost 0,517; B: XGBoost 0,655, SVM 0,651). **XGBoost** có ROC-AUC cao nhất ở cả hai phiên bản (0,727 và 0,858) và F1 lớp Dropout cao nhất ở B (0,698); ở A, F1 lớp Dropout cao nhất là SVM (0,549). Random Forest không vượt trội dù đã tối ưu tham số.
4. **Recall lớp Dropout** chỉ đạt khoảng 0,52–0,55 (A) và 0,62–0,63 (B): với phiên bản A, mô hình bỏ sót gần một nửa sinh viên sẽ bỏ học. Lớp **Enrolled** vẫn là lớp khó nhất (ranh giới không rõ vì là sinh viên chưa kết thúc khóa học), đúng như nhận xét ở Nhiệm vụ 3.

## 5. Kết quả hồi quy điểm học kỳ 2 (thang 0–20)

| Mô hình | Phiên bản | MAE | RMSE | R² | RMSE CV (Train) |
|---|---|---|---|---|---|
| Random Forest | A | 1,000 | 1,243 | 0,231 | 1,220 |
| Gradient Boosting | A | 0,990 | 1,234 | 0,242 | 1,221 |
| XGBoost | A | 0,982 | 1,225 | 0,253 | 1,221 |
| Random Forest | B | 0,739 | 0,976 | 0,526 | 0,943 |
| Gradient Boosting | B | 0,736 | 0,961 | 0,540 | 0,935 |
| XGBoost | B | 0,731 | 0,956 | 0,545 | 0,931 |

Độ lệch chuẩn của điểm HK2 trên tập này là 1,38, nên RMSE 1,225–1,243 (A) chỉ giảm sai số khoảng 10–11% so với dự đoán bằng trung bình; RMSE 0,956–0,976 (B) giảm khoảng 30%.

**Nhận xét:** (1) Phiên bản A chỉ giải thích được khoảng 23–25% phương sai điểm HK2, còn B giải thích được 53–55%; muốn dự đoán điểm HK2 tốt cần biết điểm HK1. (2) Ba mô hình gần như ngang nhau (R² chênh tối đa 0,022 ở A và 0,019 ở B); XGBoost cao nhất ở cả hai phiên bản, tiếp theo là Gradient Boosting, Random Forest thấp nhất. (3) So với Linear Regression của NV4 (A: RMSE 1,273, R² 0,193; B: RMSE 1,004, R² 0,498), cả ba mô hình cây đều tốt hơn; bootstrap ở NV6 cho thấy RMSE của XGBoost thấp hơn Linear Regression có ý nghĩa ở cả hai phiên bản.

## 6. Phân tích yếu tố ảnh hưởng (feature importance)

**Phương pháp:** *permutation importance* trên tập Test: xáo trộn ngẫu nhiên một cột (10 lần) rồi đo mức giảm macro-F1, Recall Dropout (phân loại) hoặc R² (hồi quy). Cách này tính trên **cột gốc** (các cột one-hot của một biến được gộp lại) và không thiên lệch về biến có nhiều giá trị như độ quan trọng theo impurity của cây. Vì nhiều cột học kỳ 1 tương quan chặt với nhau (số môn đạt, tỷ lệ đạt, điểm…), mỗi cột lẻ có điểm thấp do “chia sẻ” thông tin cho nhau, nên ngoài mức cột còn đo **mức nhóm**: xáo trộn đồng thời cả nhóm (kết quả học kỳ 1, ngành học, điểm đầu vào & hình thức tuyển sinh, cá nhân, gia đình, kinh tế vĩ mô). Hình: `05_ket_qua/hinh/NV5_nhom_*.png` và `NV5_tqt_*.png`.

### 6.1. Nguy cơ bỏ học (phân loại)

| Phiên bản | Nhóm yếu tố (giảm macro-F1 khi xáo trộn, Random Forest) |
|---|---|
| A | Ngành học 0,047 › Điểm đầu vào & tuyển sinh 0,035 › Cá nhân 0,034 › Gia đình 0,033 › Kinh tế vĩ mô 0,022 |
| B | **Kết quả học kỳ 1: 0,271** › tất cả nhóm còn lại xấp xỉ 0 (từ −0,01 đến 0) |

- **Phiên bản B:** kết quả học kỳ 1 chiếm gần như toàn bộ sức dự báo (xáo trộn cả nhóm làm macro-F1 giảm 0,27–0,28 ở RF và XGBoost (0,265 ở SVM) và Recall Dropout giảm khoảng 0,30); các nhóm nhập học gần như không còn đóng góp thêm. Ở mức cột, với XGBoost **tỷ lệ môn đạt HK1** áp đảo (macro-F1 giảm 0,082; Recall Dropout giảm 0,075), kế đến là **số môn không đạt HK1** và tuổi nhập học (cùng giảm 0,020); với Random Forest các cột nổi bật là tỷ lệ đạt trên số lần đánh giá, số môn không được đánh giá và số môn không đạt HK1 – tức các đặc trưng do Nhiệm vụ 3 tạo ra thuộc nhóm hữu ích nhất. Độ quan trọng của từng cột lẻ rất thấp ở Random Forest vì các cột này thay thế được cho nhau (cần đọc ở mức nhóm).
- **Phiên bản A:** **ngành học (Course)** là biến đơn lẻ ảnh hưởng ổn định nhất ở cả RF và boosting (giảm macro-F1 0,051 ở RF và 0,062 ở XGBoost). **Tuổi nhập học** rất quan trọng với XGBoost (macro-F1 giảm 0,047, Recall Dropout giảm 0,069 khi xáo trộn; cả nhóm “cá nhân” làm macro-F1 giảm 0,055 và Recall Dropout giảm 0,101), kế đến là tỷ lệ thất nghiệp, học vấn/nghề của mẹ, điểm đầu vào và điểm học vấn trước đó (thứ tự khác nhau tùy mô hình). Thứ tự các biến sau ngành học **không ổn định giữa RF và boosting** nên chỉ nên kết luận ở mức nhóm.
- Cần thận trọng khi diễn giải: các chỉ số kinh tế vĩ mô (thất nghiệp, lạm phát, GDP) có giá trị chung cho cả khóa/năm tuyển sinh, mô hình có thể dùng chúng như dấu hiệu “khóa nhập học” hơn là nguyên nhân thực sự; đây là quan hệ thống kê, không phải quan hệ nhân quả.

### 6.2. Kết quả học tập (điểm HK2)

| Phiên bản | Nhóm yếu tố (giảm R² khi xáo trộn, Random Forest / boosting) |
|---|---|
| A | Điểm đầu vào & tuyển sinh 0,18–0,21 › Ngành học 0,14–0,15 › Kinh tế vĩ mô 0,09–0,11 › Cá nhân, Gia đình ≈ 0 |
| B | **Kết quả học kỳ 1: 0,87–0,89** › các nhóm còn lại không quá 0,03 |

- **Phiên bản B:** *điểm trung bình học kỳ 1* là yếu tố áp đảo (riêng cột này làm R² giảm 0,58–0,61), tiếp theo là tỷ lệ đạt trên số lần đánh giá và ngành học. Điều này hợp lý: điểm học kỳ sau phụ thuộc mạnh vào năng lực đã thể hiện ở học kỳ trước.
- **Phiên bản A:** ngành học (0,15) và điểm đầu vào (Admission grade 0,09; điểm học vấn trước đó) là hai yếu tố chính; thông tin gia đình và nhân khẩu học gần như không giúp dự đoán điểm.

### 6.3. So sánh phiên bản A và B
- Khi có dữ liệu học kỳ 1, **mọi yếu tố lúc nhập học bị lu mờ**: sức dự báo dồn vào kết quả học kỳ 1 (cả phân loại lẫn hồi quy). Ngành học là yếu tố nhập học duy nhất vẫn giữ được vai trò nhỏ ở B (hồi quy: 0,02–0,03).
- Ý nghĩa thực tế: phiên bản A cho phép cảnh báo sớm nhưng chỉ đạt macro-F1 ≈ 0,51–0,52; nên ưu tiên các nhóm theo **ngành học và tuổi nhập học** để hỗ trợ sớm. Sau học kỳ 1, nên theo dõi **tỷ lệ môn đạt và số môn không đạt** – các chỉ số này vừa dễ tính vừa là dấu hiệu mạnh nhất của nguy cơ bỏ học.

## 7. Hạn chế
- Kết quả dựa trên **một lần chia Train/Test** (885 mẫu Test phân loại, 720 mẫu Test hồi quy); chênh lệch nhỏ giữa các mô hình chưa chắc có ý nghĩa thống kê. Nên bổ sung Cross-Validation lặp hoặc nhiều random_state nếu cần kết luận chắc chắn.
- RandomizedSearchCV chỉ thử 20–30 tổ hợp, 3-fold; không gian tìm kiếm có thể chưa tối ưu hoàn toàn.
- Permutation importance phản ánh mức mô hình **dựa vào** biến, không phải quan hệ nhân quả; với biến tương quan chặt, điểm từng cột bị chia nhỏ (đã bổ sung đo theo nhóm để bù lại).
- Hồi quy chỉ áp dụng cho sinh viên có điểm HK2 > 0, nên không cho biết gì về sinh viên không đạt môn nào trong học kỳ 2.
- Dữ liệu là của sinh viên đại học ở **Bồ Đào Nha**, không phải sinh viên Việt Nam; các yếu tố ảnh hưởng (ngành học, kinh tế vĩ mô, hệ thống tuyển sinh) có thể không áp dụng trực tiếp trong bối cảnh trong nước.

## 8. Kết luận
Random Forest, SVM và XGBoost sau khi tối ưu tham số và xử lý mất cân bằng lớp cho kết quả gần tương đương nhau và không vượt rõ baseline Logistic Regression (macro-F1 ≈ 0,51–0,52 với A, 0,64–0,66 với B; ROC-AUC lên đến 0,73 và 0,86). Mô hình triển khai được chọn ở NV6: XGBoost cho A, Logistic Regression cho B. Với hồi quy điểm HK2, R² đạt khoảng 0,23–0,25 (A) và 0,53–0,55 (B). Yếu tố ảnh hưởng nhất là **kết quả học kỳ 1** (đặc biệt tỷ lệ môn đạt, số môn không đạt và điểm HK1) khi có sẵn; còn khi chỉ có thông tin nhập học thì **ngành học, tuổi nhập học và điểm đầu vào** là các yếu tố đáng chú ý nhất.

Chạy lại: `python nhiem_vu_5.py` rồi `python tong_hop_ket_qua.py`.

