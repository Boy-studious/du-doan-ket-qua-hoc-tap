# SO SÁNH MÔ HÌNH TRÊN HAI PHIÊN BẢN A/B

Bảng dưới lấy từ kết quả Test đã gộp. Mô hình phân loại được xếp theo F1 macro (nhãn gán theo lớp có xác suất cao nhất); hồi quy được xếp theo RMSE thấp nhất. Việc xếp hạng này chỉ mô tả lần chia hiện tại, không khẳng định ưu thế thống kê.

Lưu ý: dòng NV1 là baseline kiểm tra bộ khung, dùng tiền xử lý của NV1 (`tien_xu_ly.py`: one-hot cả `Application order` và biến nhị phân, không gộp nhóm hiếm, B không có 5 đặc trưng HK1). Các dòng NV4, NV5 dùng tiền xử lý NV3; so sánh mô hình nên dựa trên NV4 và NV5.

## Phân loại (F1 macro cao hơn tốt hơn)

| Phiên bản | Thành viên | Mô hình | Chỉ số chính | Recall Dropout |
|---|---|---|---:|---:|
| A | NV5 | SVM_tuned | 0.519 | 0.521 |
| A | NV5 | XGBoost_tuned | 0.517 | 0.553 |
| A | NV1 | LogisticRegression_baseline (tiền xử lý NV1) | 0.514 | 0.528 |
| A | NV5 | RandomForest_tuned | 0.511 | 0.546 |
| A | NV4 | LogisticRegression_baseline | 0.506 | 0.535 |
| A | NV4 | DecisionTree | 0.461 | 0.444 |
| A | NV4 | KNN | 0.433 | 0.433 |
| B | NV4 | LogisticRegression_baseline | 0.659 | 0.644 |
| B | NV5 | XGBoost_tuned | 0.655 | 0.627 |
| B | NV5 | SVM_tuned | 0.651 | 0.620 |
| B | NV1 | LogisticRegression_baseline (tiền xử lý NV1) | 0.651 | 0.637 |
| B | NV5 | RandomForest_tuned | 0.637 | 0.620 |
| B | NV4 | DecisionTree | 0.606 | 0.606 |
| B | NV4 | KNN | 0.588 | 0.595 |

## Hồi quy (RMSE thấp hơn tốt hơn)

| Phiên bản | Thành viên | Mô hình | Chỉ số chính | Recall Dropout |
|---|---|---|---:|---:|
| A | NV5 | XGBoost_tuned | 1.225 | — |
| A | NV5 | GradientBoosting_tuned | 1.234 | — |
| A | NV5 | RandomForest_tuned | 1.243 | — |
| A | NV4 | LinearRegression_baseline | 1.273 | — |
| B | NV5 | XGBoost_tuned | 0.956 | — |
| B | NV5 | GradientBoosting_tuned | 0.961 | — |
| B | NV5 | RandomForest_tuned | 0.976 | — |
| B | NV4 | LinearRegression_baseline | 1.004 | — |

## Kết luận sử dụng

Chênh lệch F1 macro giữa các mô hình mạnh chỉ khoảng 1 điểm phần trăm. Việc chọn mô hình triển khai được thực hiện ở `nhiem_vu_6_danh_gia_bo_sung.py` (báo cáo `06_bao_cao/BAO_CAO_DANH_GIA_BO_SUNG.md`): chọn ngưỡng cảnh báo Dropout bằng kiểm định chéo trên Train, so sánh bằng khoảng tin cậy bootstrap. Kết quả: phiên bản A dùng XGBoost, phiên bản B dùng Logistic Regression; hồi quy dùng XGBoost cho cả hai phiên bản. Không nên dùng Accuracy riêng lẻ do nhãn phân loại mất cân bằng. Phiên bản A cho cảnh báo sớm; B có thêm HK1 nên chỉ sử dụng sau khi đã có kết quả HK1.

Ứng dụng minh họa nằm ở `app.py`; chạy bằng `streamlit run app.py`. Dữ liệu thuộc sinh viên Bồ Đào Nha, nên cần đánh giá lại trước khi áp dụng cho sinh viên Việt Nam.
