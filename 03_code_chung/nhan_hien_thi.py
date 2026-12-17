"""Nhãn hiển thị cho các mã danh mục của bộ UCI 697 (theo mô tả biến trên trang UCI).

Chỉ dùng cho giao diện (app.py) và biểu đồ EDA; mô hình vẫn nhận mã số gốc.
"""

TINH_TRANG_HON_NHAN = {1: "Độc thân", 2: "Đã kết hôn", 3: "Góa", 4: "Ly hôn",
                       5: "Sống chung không đăng ký", 6: "Ly thân hợp pháp"}

HINH_THUC_TUYEN_SINH = {
    1: "Đợt 1 – chỉ tiêu chung", 2: "Nghị định 612/93", 5: "Đợt 1 – chỉ tiêu riêng (đảo Azores)",
    7: "Đã có bằng đại học khác", 10: "Nghị định 854-B/99", 15: "Sinh viên quốc tế (cử nhân)",
    16: "Đợt 1 – chỉ tiêu riêng (đảo Madeira)", 17: "Đợt 2 – chỉ tiêu chung", 18: "Đợt 3 – chỉ tiêu chung",
    26: "Nghị định 533-A/99 b2 (kế hoạch khác)", 27: "Nghị định 533-A/99 b3 (cơ sở khác)",
    39: "Trên 23 tuổi", 42: "Chuyển trường", 43: "Chuyển ngành",
    44: "Có bằng chuyên môn hóa công nghệ", 51: "Đổi trường/ngành", 53: "Có bằng chu kỳ ngắn",
    57: "Đổi trường/ngành (quốc tế)",
}

NGANH_HOC = {
    33: "Công nghệ sản xuất nhiên liệu sinh học", 171: "Thiết kế hoạt hình và đa phương tiện",
    8014: "Công tác xã hội (buổi tối)", 9003: "Nông học", 9070: "Thiết kế truyền thông",
    9085: "Điều dưỡng thú y", 9119: "Kỹ thuật tin học", 9130: "Chăn nuôi ngựa", 9147: "Quản trị",
    9238: "Công tác xã hội", 9254: "Du lịch", 9500: "Điều dưỡng", 9556: "Vệ sinh răng miệng",
    9670: "Quản trị quảng cáo và marketing", 9773: "Báo chí và truyền thông",
    9853: "Giáo dục cơ bản", 9991: "Quản trị (buổi tối)",
}

TRINH_DO = {
    1: "THPT (lớp 12) hoặc tương đương", 2: "Đại học – cử nhân (bachelor)", 3: "Đại học – bằng cấp (degree)",
    4: "Thạc sĩ", 5: "Tiến sĩ", 6: "Đã theo học đại học", 9: "Lớp 12 – chưa hoàn thành",
    10: "Lớp 11 – chưa hoàn thành", 11: "Lớp 7 (hệ cũ)", 12: "Khác – lớp 11", 13: "Năm 2 khóa THPT bổ túc",
    14: "Lớp 10", 15: "Lớp 10 – chưa hoàn thành", 18: "Khóa thương mại tổng quát",
    19: "Cơ bản chu kỳ 3 (lớp 9–11) hoặc tương đương", 20: "Khóa THPT bổ túc",
    22: "Khóa kỹ thuật – nghề", 25: "Khóa THPT bổ túc – chưa hoàn thành", 26: "Lớp 7",
    27: "Chu kỳ 2 khóa THPT phổ thông", 29: "Lớp 9 – chưa hoàn thành", 30: "Lớp 8",
    31: "Khóa tổng quát Hành chính và Thương mại", 33: "Khóa bổ sung Kế toán và Hành chính",
    34: "Không rõ", 35: "Không biết đọc, viết", 36: "Biết đọc nhưng chưa hết lớp 4",
    37: "Cơ bản chu kỳ 1 (lớp 4–5) hoặc tương đương", 38: "Cơ bản chu kỳ 2 (lớp 6–8) hoặc tương đương",
    39: "Khóa chuyên môn hóa công nghệ", 40: "Đại học – bằng cấp (chu kỳ 1)",
    41: "Khóa nghiên cứu chuyên sâu bậc cao", 42: "Khóa kỹ thuật bậc cao", 43: "Thạc sĩ (chu kỳ 2)",
    44: "Tiến sĩ (chu kỳ 3)",
}

QUOC_TICH = {
    1: "Bồ Đào Nha", 2: "Đức", 6: "Tây Ban Nha", 11: "Ý", 13: "Hà Lan", 14: "Anh", 17: "Litva",
    21: "Angola", 22: "Cabo Verde", 24: "Guinea", 25: "Mozambique", 26: "São Tomé", 32: "Thổ Nhĩ Kỳ",
    41: "Brazil", 62: "Romania", 100: "Moldova", 101: "Mexico", 103: "Ukraina", 105: "Nga",
    108: "Cuba", 109: "Colombia",
}

# Nghề nghiệp: mã 0–10 là nhóm nghề chính (ISCO), 90/99 là trường hợp khác,
# mã 3 chữ số 1xy là nhóm con của nhóm nghề chính x (x = 0 là lực lượng vũ trang).
_NHOM_NGHE = {
    0: "Sinh viên", 1: "Lãnh đạo, quản lý", 2: "Chuyên gia trí thức, khoa học",
    3: "Kỹ thuật viên, chuyên môn bậc trung", 4: "Nhân viên hành chính",
    5: "Dịch vụ cá nhân, an ninh, bán hàng", 6: "Nông, lâm, ngư nghiệp có kỹ năng",
    7: "Công nhân công nghiệp, xây dựng, thủ công", 8: "Vận hành máy, lắp ráp",
    9: "Lao động phổ thông", 10: "Lực lượng vũ trang", 90: "Trường hợp khác", 99: "(Để trống)",
}


def nhan_nghe(ma):
    ma = int(ma)
    if ma in _NHOM_NGHE:
        return _NHOM_NGHE[ma]
    if 100 <= ma < 200:
        nhom = (ma // 10) % 10
        nhom = 10 if nhom == 0 else nhom
        return f"{_NHOM_NGHE[nhom]} (nhóm con {ma})"
    return f"Mã {ma}"


GIOI_TINH = {0: "Nữ", 1: "Nam"}
CO_KHONG = {0: "Không", 1: "Có"}
BUOI_HOC = {0: "Buổi tối", 1: "Ban ngày"}

BANG_NHAN = {
    "Marital status": TINH_TRANG_HON_NHAN,
    "Application mode": HINH_THUC_TUYEN_SINH,
    "Course": NGANH_HOC,
    "Previous qualification": TRINH_DO,
    "Mother's qualification": TRINH_DO,
    "Father's qualification": TRINH_DO,
    "Nacionality": QUOC_TICH,
    "Gender": GIOI_TINH,
    "Displaced": CO_KHONG,
    "Educational special needs": CO_KHONG,
    "International": CO_KHONG,
    "Daytime/evening attendance": BUOI_HOC,
    "Debtor": CO_KHONG,
    "Tuition fees up to date": CO_KHONG,
    "Scholarship holder": CO_KHONG,
}


def nhan_ma(cot, ma):
    """Trả về chuỗi 'nhãn (mã)' cho một giá trị mã của cột."""
    try:
        ma = int(ma)
    except (TypeError, ValueError):
        return str(ma)
    if cot in ("Mother's occupation", "Father's occupation"):
        return f"{nhan_nghe(ma)} ({int(ma)})" if int(ma) < 100 else nhan_nghe(ma)
    bang = BANG_NHAN.get(cot)
    if bang is None:
        return str(ma)
    return f"{bang.get(int(ma), 'Mã ' + str(int(ma)))} ({int(ma)})"
