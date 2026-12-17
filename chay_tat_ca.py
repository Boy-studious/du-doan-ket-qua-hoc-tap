"""Chạy toàn bộ dự án theo đúng thứ tự.

Chạy:  python chay_tat_ca.py            (đầy đủ, khoảng 15–25 phút)
       python chay_tat_ca.py --nhanh    (chạy thử: NV5, NV6 giảm số lần lặp; KẾT QUẢ KHÔNG DÙNG ĐỂ BÁO CÁO)
"""
import os
import subprocess
import sys
import time

GOC = os.path.dirname(os.path.abspath(__file__))
NHANH = "--nhanh" in sys.argv

CAC_BUOC = [
    ("NV1 – kiểm tra bộ khung", ["chay_thu.py"]),
    ("NV3 – tiền xử lý, dữ liệu sạch A/B", ["nhiem_vu_3.py"]),
    ("NV2 – EDA", ["nhiem_vu_2_eda.py"]),
    ("NV4 – mô hình cơ sở", ["nhiem_vu_4.py"]),
    ("NV5 – mô hình nâng cao", ["nhiem_vu_5.py"] + (["--nhanh"] if NHANH else [])),
    ("NV6 – đánh giá bổ sung, lưu mô hình", ["nhiem_vu_6_danh_gia_bo_sung.py"] + (["--nhanh"] if NHANH else [])),
    ("Tổng hợp kết quả", ["tong_hop_ket_qua.py"]),
]

for ten, lenh in CAC_BUOC:
    print("=" * 70, f"\n{ten}\n", "=" * 70, sep="", flush=True)
    t0 = time.time()
    kq = subprocess.run([sys.executable, *lenh], cwd=GOC)
    if kq.returncode != 0:
        sys.exit(f"Dừng: bước '{ten}' lỗi (mã {kq.returncode}).")
    print(f"-> xong sau {time.time() - t0:.0f}s\n", flush=True)
print("Hoàn tất. Chạy ứng dụng: streamlit run app.py")
