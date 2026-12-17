import os
import sys

from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

thu_muc_goc = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(thu_muc_goc, "03_code_chung"))

from ham_chung import danh_gia_hoi_quy

# Tạo dữ liệu hồi quy mẫu
X, y = make_regression(
    n_samples=200,
    n_features=5,
    noise=10,
    random_state=42
)

# Chia dữ liệu train/test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Huấn luyện mô hình
model = LinearRegression()
model.fit(X_train, y_train)

# Đánh giá mô hình
ket_qua = danh_gia_hoi_quy(model, X_test, y_test)

print("KẾT QUẢ KIỂM THỬ HÀM ĐÁNH GIÁ HỒI QUY")

for ten, gia_tri in ket_qua.items():
    print(f"{ten}: {gia_tri}")

print("\nKiểm thử hoàn tất.")