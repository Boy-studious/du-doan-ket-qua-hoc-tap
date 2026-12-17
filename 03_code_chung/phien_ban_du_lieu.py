"""
Quy định đầu vào A/B cho UCI 697.

A: Thông tin nền tại thời điểm nhập học.
B: A + kết quả học kỳ 1.

Không đưa Target vào dữ liệu đầu vào X.
"""

COT_TARGET = "Target"

COT_A = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Gender",
    "Age at enrollment",
    "International",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

COT_HK1 = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
]

PHIEN_BAN = {
    "A": COT_A,
    "B": COT_A + COT_HK1,
}

COT_DANH_MUC = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Gender",
    "International",
]

NHAN = {
    "Dropout": 0,
    "Enrolled": 1,
    "Graduate": 2,
}

TEN_NHAN = {
    v: k for k, v in NHAN.items()
}


def lay_cot(phien_ban):
    """Trả về danh sách cột tương ứng phiên bản A hoặc B."""

    phien_ban = phien_ban.upper()

    if phien_ban not in PHIEN_BAN:
        raise ValueError("Phiên bản phải là A hoặc B.")

    return PHIEN_BAN[phien_ban].copy()


def kiem_tra_cot(df, phien_ban):
    """Kiểm tra các cột cần thiết trước khi tạo dữ liệu đầu vào."""

    phien_ban = phien_ban.upper()
    cac_cot = lay_cot(phien_ban)

    if COT_TARGET not in df.columns:
        raise ValueError("Không tìm thấy cột Target.")

    if df.columns.duplicated().any():
        raise ValueError("Dữ liệu có tên cột bị trùng.")

    cot_thieu = [
        cot for cot in cac_cot
        if cot not in df.columns
    ]

    if cot_thieu:
        raise ValueError(
            f"Thiếu cột của phiên bản {phien_ban}: {cot_thieu}"
        )

    if COT_TARGET in cac_cot:
        raise ValueError(
            "Target không được phép nằm trong dữ liệu X."
        )

    return True