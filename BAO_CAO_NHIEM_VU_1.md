# NHIỆM VỤ 1: KHUNG DỰ ÁN VÀ HÀM DÙNG CHUNG

## 1. Mục tiêu
Xây dựng cấu trúc dự án, môi trường thực nghiệm và các hàm dùng chung để các thành viên triển khai, đánh giá và tổng hợp mô hình thống nhất.

## 2. Bộ dữ liệu
Sử dụng bộ dữ liệu UCI “Predict Students' Dropout and Academic Success” (ID 697), gồm 4.424 bản ghi, 36 thuộc tính đầu vào gốc và biến mục tiêu `Target` với ba lớp: Dropout, Enrolled, Graduate. File CSV sử dụng dấu phân cách chấm phẩy.

## 3. Môi trường và công cụ
- Hệ điều hành: Windows và macOS (mã nguồn chạy được trên cả hai).
- Ngôn ngữ: Python.
- IDE: Visual Studio Code.
- Thư viện: pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, streamlit, Jupyter, ipykernel (phiên bản cố định trong `requirements.txt`).
- Môi trường ảo: `venv` (thư mục `.venv`).

## 4. Cấu trúc dự án
Trình bày cây thư mục theo cấu trúc thực tế trong gói dự án. Nêu chức năng của các thư mục dữ liệu thô, dữ liệu sạch, mã dùng chung, notebook, kết quả và báo cáo.

## 5. Quy trình chia Train/Test
Dữ liệu được chia thành 80% Train và 20% Test. Với phân loại nhiều lớp, sử dụng stratified sampling để giữ tỷ lệ các lớp ở hai tập. Giá trị `random_state=42` được cố định nhằm bảo đảm khả năng tái lập. Mọi bước điền giá trị thiếu, mã hóa và chuẩn hóa được đặt trong Pipeline và chỉ học tham số từ tập Train.

## 6. Hai phiên bản đầu vào
Phiên bản A mô phỏng dự đoán tại thời điểm nhập học, sử dụng các thông tin nền và tuyển sinh. Phiên bản B mô phỏng dự đoán sau khi kết thúc học kỳ 1, bổ sung sáu thuộc tính kết quả học kỳ 1. Không sử dụng Target làm đầu vào và không sử dụng thuộc tính học kỳ 2. Các biến có thời điểm ghi nhận chưa rõ cần được xác minh trước khi đưa vào mô hình.

## 7. Bộ chỉ số đánh giá
Đối với phân loại: Accuracy, Precision, Recall, F1-score (macro và từng lớp), ROC-AUC đa lớp theo One-vs-Rest (macro), Confusion Matrix.
Đối với hồi quy: MAE, MSE, RMSE và R².

## 8. Quy chuẩn tổng hợp
Mỗi thành viên lưu kết quả theo cùng định dạng CSV, gồm mã thành viên, tên mô hình, loại bài toán, phiên bản đầu vào, random_state, tỷ lệ Test và các chỉ số. Nhóm trưởng ghép các file kết quả thành bảng tổng hợp.

## 9. Kết luận
Nhiệm vụ 1 cung cấp nền tảng kỹ thuật và quy chuẩn thực nghiệm thống nhất cho các thành viên. Kết quả Logistic Regression trong `chay_thu.py` (chạy cả A và B) chỉ nhằm kiểm tra môi trường và quy trình ban đầu; không xem là kết quả cuối cùng của đồ án.
