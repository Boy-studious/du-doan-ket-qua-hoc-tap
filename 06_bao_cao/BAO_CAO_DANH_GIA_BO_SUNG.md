# NHIỆM VỤ 6: ĐÁNH GIÁ BỔ SUNG CHO MÔ HÌNH TRIỂN KHAI

Tạo bởi `nhiem_vu_6_danh_gia_bo_sung.py`. Mọi lựa chọn (ngưỡng) chỉ dùng tập Train; tập Test chỉ dùng để báo cáo.

## 1. Mô hình triển khai đã lưu

Mô hình phân loại và hồi quy được huấn luyện trên Train (XGBoost dùng tham số tốt nhất của NV5) và lưu trong `05_ket_qua/mo_hinh/`; `app.py` nạp trực tiếp các file này nên kết quả trong ứng dụng trùng với kết quả báo cáo ở đây. Phiên bản thư viện: python 3.13.18, scikit-learn 1.9.1, xgboost 3.4.1, pandas 3.1.2, numpy 2.5.5.

Lưu ý tái lập: XGBoost (`tree_method="hist"`) không cho kết quả giống hệt nhau giữa các máy/hệ điều hành khác nhau, nên số liệu của mô hình lưu có thể lệch nhẹ (khoảng ±0,01 F1 macro) so với bảng NV5 được chạy trên máy khác.

## 2. Chọn ngưỡng cảnh báo Dropout

Quy tắc: gán Dropout khi P(Dropout) ≥ t. Ngưỡng t được chọn trên dự đoán out-of-fold 5-fold của tập Train: t nhỏ nhất trong lưới 0,20–0,60 sao cho F1 macro không giảm quá 0,01 so với cách gán lớp có xác suất cao nhất. Cùng quy tắc được áp dụng cho Logistic Regression.

| Phiên bản | Mô hình | Cách gán nhãn | Ngưỡng | F1 macro | Recall Dropout | Precision Dropout | Recall Enrolled |
|---|---|---|---:|---:|---:|---:|---:|
| A | LogisticRegression | lớp xác suất cao nhất | — | 50,58% | 53,52% | 58,46% | 46,54% |
| A | LogisticRegression | ngưỡng đã chọn | 0,34 | 48,31% | 61,97% | 52,54% | 33,33% |
| A | XGBoost | lớp xác suất cao nhất | — | 51,51% | 54,93% | 54,74% | 40,88% |
| A | XGBoost | ngưỡng đã chọn | 0,33 | 50,76% | 62,68% | 52,66% | 32,70% |
| B | LogisticRegression | lớp xác suất cao nhất | — | 65,90% | 64,44% | 77,87% | 60,38% |
| B | LogisticRegression | ngưỡng đã chọn | 0,30 | 64,15% | 77,46% | 68,54% | 42,77% |
| B | XGBoost | lớp xác suất cao nhất | — | 64,85% | 63,73% | 77,35% | 55,35% |
| B | XGBoost | ngưỡng đã chọn | 0,35 | 64,14% | 67,96% | 73,11% | 48,43% |

Hình: `05_ket_qua/hinh/NV6_nguong.png` (đường đánh đổi Recall/Precision Dropout theo ngưỡng).

## 3. Khoảng tin cậy bootstrap (1000 lần, ghép cặp trên tập Test)

| Phiên bản | Chỉ số | Cách gán nhãn | Logistic Regression | XGBoost | Hiệu XGB − LR [KTC 95%] |
|---|---|---|---|---|---|
| A | F1 macro | xác suất cao nhất | 0,506 [0,473; 0,539] | 0,514 [0,482; 0,548] | 0,008 [-0,019; 0,038] |
| A | Recall Dropout | xác suất cao nhất | 0,534 [0,475; 0,592] | 0,548 [0,492; 0,605] | 0,014 [-0,031; 0,058] |
| A | ROC-AUC | xác suất cao nhất | 0,704 [0,675; 0,730] | 0,726 [0,698; 0,751] | 0,022 [0,006; 0,038] |
| A | F1 macro | ngưỡng đã chọn | 0,483 [0,452; 0,516] | 0,507 [0,473; 0,540] | 0,024 [-0,005; 0,054] |
| A | Recall Dropout | ngưỡng đã chọn | 0,618 [0,559; 0,673] | 0,625 [0,567; 0,678] | 0,007 [-0,034; 0,048] |
| A | RMSE hồi quy (LinearRegression vs XGBoost) | – | 1,274 [1,209; 1,340] | 1,226 [1,162; 1,289] | -0,047 [-0,072; -0,024] |
| B | F1 macro | xác suất cao nhất | 0,658 [0,627; 0,689] | 0,647 [0,614; 0,679] | -0,011 [-0,033; 0,015] |
| B | Recall Dropout | xác suất cao nhất | 0,643 [0,585; 0,699] | 0,636 [0,579; 0,692] | -0,007 [-0,052; 0,037] |
| B | ROC-AUC | xác suất cao nhất | 0,848 [0,826; 0,868] | 0,855 [0,835; 0,875] | 0,007 [-0,003; 0,018] |
| B | F1 macro | ngưỡng đã chọn | 0,640 [0,607; 0,672] | 0,640 [0,609; 0,671] | -0,000 [-0,028; 0,026] |
| B | Recall Dropout | ngưỡng đã chọn | 0,773 [0,724; 0,824] | 0,678 [0,625; 0,736] | -0,095 [-0,133; -0,056] |
| B | RMSE hồi quy (LinearRegression vs XGBoost) | – | 1,004 [0,948; 1,058] | 0,954 [0,900; 1,004] | -0,050 [-0,073; -0,027] |

Khoảng tin cậy của hiệu chứa 0 nghĩa là chưa đủ bằng chứng để nói mô hình nào tốt hơn trên tập Test 885 mẫu.

**Mô hình phân loại triển khai** (quy tắc: Recall Dropout tại ngưỡng đã chọn; nếu tương đương thì xét ROC-AUC):

- Phiên bản A: **XGBoost**, ngưỡng 0,33 – Recall Dropout tương đương (KTC 95% của hiệu chứa 0); chọn theo ROC-AUC cao hơn. Test: F1 macro 50,76%, Recall Dropout 62,68%, Precision Dropout 52,66%, ROC-AUC 72,61%.
- Phiên bản B: **LogisticRegression**, ngưỡng 0,30 – Recall Dropout tại ngưỡng đã chọn cao hơn có ý nghĩa (KTC 95% của hiệu không chứa 0). Test: F1 macro 64,15%, Recall Dropout 77,46%, Precision Dropout 68,54%, ROC-AUC 84,82%.

Hồi quy triển khai XGBoost ở cả hai phiên bản: RMSE thấp hơn Linear Regression có ý nghĩa (KTC của hiệu nằm hoàn toàn dưới 0).

## 4. Độ nhạy khi thêm ba biến tài chính

| Đầu vào | Mô hình | F1 macro | Recall Dropout | ROC-AUC |
|---|---|---:|---:|---:|
| A | LogisticRegression | 50,58% | 53,52% | 70,39% |
| A | XGBoost | 51,51% | 54,93% | 72,61% |
| A + tài chính | LogisticRegression | 54,56% | 57,75% | 75,61% |
| A + tài chính | XGBoost | 55,41% | 58,80% | 77,57% |
| B | LogisticRegression | 65,90% | 64,44% | 84,82% |
| B | XGBoost | 64,85% | 63,73% | 85,54% |
| B + tài chính | LogisticRegression | 65,75% | 67,61% | 86,12% |
| B + tài chính | XGBoost | 67,18% | 67,96% | 86,89% |

Các biến tài chính chưa rõ thời điểm ghi nhận (có thể được cập nhật sau khi sinh viên đã ngừng học), nên mức tăng ở bảng trên là cận trên của lợi ích, không được dùng cho mô hình chính.

## 5. Giới hạn của mô hình hồi quy

| Phiên bản | SV Test | SV Test có điểm HK2 = 0 | Tỷ lệ điểm HK2 = 0 trong nhóm dự đoán Dropout | … trong nhóm còn lại |
|---|---:|---:|---:|---:|
| A | 885 | 165 | 31,95% | 10,42% |
| B | 885 | 165 | 46,42% | 2,84% |

Mô hình hồi quy chỉ học trên sinh viên có điểm HK2 > 0, nên nó ước lượng điểm HK2 *với điều kiện sinh viên còn có môn đạt ở HK2*. Trong nhóm bị dự đoán Dropout, tỷ lệ thực tế có điểm HK2 = 0 cao hơn nhiều so với nhóm còn lại (bảng trên), nên với nhóm này ứng dụng không hiển thị điểm dự đoán mà chỉ ghi rõ giới hạn.
