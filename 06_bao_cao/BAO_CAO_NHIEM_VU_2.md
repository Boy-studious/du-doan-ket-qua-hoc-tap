# NHIỆM VỤ 2: THU THẬP DỮ LIỆU VÀ PHÂN TÍCH KHÁM PHÁ

## Nguồn và cấu trúc

Nhóm sử dụng bộ UCI *Predict Students' Dropout and Academic Success* (ID 697). File `01_du_lieu_tho/data.csv` có **4,424 dòng**, **36 thuộc tính** và nhãn `Target`; CSV được đọc bằng dấu `;`. Mỗi dòng là một sinh viên đại học tại Bồ Đào Nha.

## Kiểm tra và phân bố nhãn

- Thiếu: **0** ô; trùng toàn dòng: **0**.
- Dropout: **1,421 (32.12%)**; Enrolled: **794 (17.95%)**; Graduate: **2,209 (49.93%)**.
- Nhãn mất cân bằng; vì vậy đánh giá nên xem macro-F1 và Recall Dropout cùng Accuracy.

## Khám phá kết quả học tập và đặc trưng

Điểm học kỳ bằng 0 được giữ nguyên trong dữ liệu nguồn nhưng không xem là điểm trung bình thực: thường là không có môn nào đạt. So sánh phân phối điểm trong biểu đồ chỉ dùng quan sát có điểm > 0. Biểu đồ ngành cho thấy tỷ lệ Dropout khác nhau theo ngành; các nhóm có ít sinh viên cần được diễn giải thận trọng. Tuổi nhập học nằm trong khoảng 17–70 (trung vị 20). JSON kèm theo chứa tỷ lệ Dropout theo giới tính (mã 1 = nam, 0 = nữ theo mô tả của UCI), học bổng, tình trạng thanh toán học phí và nợ học phí; đây là mô tả đơn biến, không điều chỉnh các yếu tố khác.

## Sản phẩm EDA

- `05_ket_qua/thong_ke_eda_NV2.json`: thống kê cấu trúc, thiếu/trùng, phân bố nhãn, tuổi, ngành và tương quan.
- `05_ket_qua/phan_bo_nhan_NV2.csv`: bảng phân bố nhãn.
- `05_ket_qua/hinh/NV2_*.png`: phân bố nhãn, điểm theo nhãn, tỷ lệ Dropout theo ngành/tuổi/các yếu tố nhân khẩu học và heatmap tương quan.

Tương quan chỉ phản ánh liên hệ thống kê, không chứng minh quan hệ nhân quả. Bộ dữ liệu là của Bồ Đào Nha, nên kết luận không mặc nhiên đại diện cho sinh viên Việt Nam.
