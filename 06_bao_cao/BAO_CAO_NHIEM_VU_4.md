# NHIỆM VỤ 4: MÔ HÌNH NHÓM CƠ SỞ

## Thiết lập

Phân loại sử dụng Logistic Regression làm baseline, KNN và Decision Tree; hồi quy điểm HK2 dùng Linear Regression baseline. KNN và Decision Tree được chọn tham số bằng RandomizedSearchCV 3-fold, tối ưu macro-F1. Linear Regression được đánh giá bằng 3-fold CV với RMSE. Mọi CV chỉ dùng Train; Test 20% được đánh giá một lần. Cùng cách chia stratified, random_state=42 được kế thừa từ NV3.

Hồi quy chỉ dùng các quan sát có điểm HK2 > 0. Pipeline mã hóa danh mục và chuẩn hóa số được fit bên trong tập train. B chỉ chứa thông tin đầu vào và kết quả HK1, không đưa biến HK2 vào X.

## Kết quả Test

| Bài toán | Phiên bản | Mô hình | Accuracy | F1 macro | Recall Dropout | MAE | RMSE | R² |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| phan_loai | A | LogisticRegression_baseline | 0.531 | 0.506 | 0.535 | — | — | — |
| phan_loai | A | KNN | 0.508 | 0.433 | 0.433 | — | — | — |
| phan_loai | A | DecisionTree | 0.495 | 0.461 | 0.444 | — | — | — |
| hoi_quy | A | LinearRegression_baseline | — | — | — | 1.019 | 1.273 | 0.193 |
| phan_loai | B | LogisticRegression_baseline | 0.696 | 0.659 | 0.644 | — | — | — |
| phan_loai | B | KNN | 0.690 | 0.588 | 0.595 | — | — | — |
| phan_loai | B | DecisionTree | 0.635 | 0.606 | 0.606 | — | — | — |
| hoi_quy | B | LinearRegression_baseline | — | — | — | 0.788 | 1.004 | 0.498 |

## Cross-Validation và tham số

Kết quả từng fold/tóm tắt CV và tham số tốt nhất nằm trong `05_ket_qua/ket_qua_NV4_cv.csv`. Chạy lại `python nhiem_vu_4.py` để tái tạo bảng Test, CV và báo cáo.

## Diễn giải

So sánh mô hình bằng macro-F1 và Recall Dropout cùng Accuracy; lớp Enrolled có thể khó phân biệt do trạng thái chưa kết thúc khóa học. Với hồi quy, so sánh RMSE/MAE/R² với các mô hình NV5 trên cùng tập Test. Kết luận mô hình tốt nhất chỉ áp dụng cho cách chia hiện tại; khác biệt nhỏ không chứng minh ưu thế thống kê.
