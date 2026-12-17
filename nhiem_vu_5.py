"""
NHIỆM VỤ 5 – Mô hình nâng cao và phân tích yếu tố ảnh hưởng.

Chạy:  python nhiem_vu_5.py   (macOS / Linux: python3 nhiem_vu_5.py)
Cần chạy nhiem_vu_3.py trước (để có 02_du_lieu_sach/). Thêm tham số --nhanh để chạy thử nhanh.

- Phân loại 3 lớp: Random Forest, SVM, XGBoost
- Hồi quy điểm HK2: Random Forest, Gradient Boosting, XGBoost
- Tối ưu tham số RandomizedSearchCV (CV chỉ trên Train), trên cả phiên bản A và B
- Mất cân bằng lớp: class_weight / sample_weight
- Feature importance (permutation importance trên Test), so sánh A và B

Đầu ra:
- 05_ket_qua/ket_qua_NV5.csv                    : bảng kết quả theo định dạng chung
- 05_ket_qua/NV5_tham_so_tot_nhat.csv           : tham số tối ưu + điểm CV
- 05_ket_qua/NV5_tam_quan_trong_<bai_toan>.csv  : feature importance
- 05_ket_qua/NV5_tam_quan_trong_nhom_<bai_toan>.csv : importance theo nhóm yếu tố
- 05_ket_qua/hinh/NV5_*.png                     : biểu đồ feature importance
"""
import json
import warnings
import os
import sys
import time

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, "03_code_chung"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from dac_trung import COT_CO_DIEM_HK2, COT_DIEM_HK2, COT_NHAN_3_LOP, doc_du_lieu_sach
from ham_chung import RANDOM_STATE, TEST_SIZE, danh_gia_hoi_quy, danh_gia_phan_loai, ghi_ket_qua
from mo_hinh_nang_cao import (CO_XGBOOST, bat_xac_suat_svm, danh_sach_hoi_quy,
                              danh_sach_phan_loai, tinh_tam_quan_trong, tinh_tam_quan_trong_nhom,
                              toi_uu_tham_so)

warnings.filterwarnings("ignore", category=FutureWarning)  # SVC(probability=True) bị cảnh báo ở sklearn mới
NHANH = "--nhanh" in sys.argv
FILE_KQ = "ket_qua_NV5.csv"
THU_MUC_KQ = os.path.join(GOC, "05_ket_qua")
THU_MUC_HINH = os.path.join(THU_MUC_KQ, "hinh")
os.makedirs(THU_MUC_HINH, exist_ok=True)

if not CO_XGBOOST:
    print("CẢNH BÁO: chưa cài xgboost (pip install xgboost) -> dùng HistGradientBoosting thay thế.\n")

bang_tham_so, bang_quan_trong = [], {"phan_loai": [], "hoi_quy": []}
bang_nhom = {"phan_loai": [], "hoi_quy": []}


def ghi(ten, bai_toan, pb, tim, chi_so, cau_hinh, thoi_gian):
    chi_so = dict(chi_so)
    chi_so["cv_best_score"] = float(tim.best_score_)  # f1_macro (PL) hoặc -RMSE (HQ), tính trên Train
    chi_so["best_params_json"] = json.dumps(
        {k.replace("mo_hinh__", ""): v for k, v in tim.best_params_.items()}, default=str)
    chi_so["thuat_toan_thuc_te"] = cau_hinh["ten_thuc_te"]
    ghi_ket_qua(FILE_KQ, ten + "_tuned", bai_toan, pb, chi_so, thanh_vien="NV5")
    bang_tham_so.append({"task": bai_toan, "version": pb, "model": ten + "_tuned",
                         "thuat_toan_thuc_te": cau_hinh["ten_thuc_te"],
                         "cv_best_score": tim.best_score_, "best_params": chi_so["best_params_json"],
                         "thoi_gian_giay": round(thoi_gian, 1)})


# ====================================================================== PHÂN LOẠI
if os.path.exists(os.path.join(THU_MUC_KQ, FILE_KQ)):
    os.remove(os.path.join(THU_MUC_KQ, FILE_KQ))  # chạy lại từ đầu, tránh lẫn kết quả cũ

print("=" * 70, "\nPHÂN LOẠI 3 LỚP (Dropout / Enrolled / Graduate)\n", "=" * 70, sep="")
for pb in ["A", "B"]:
    X, y, chia = doc_du_lieu_sach(pb)
    tr, te = (chia == "train").values, (chia == "test").values
    X_tr, X_te, y_tr, y_te = X[tr], X[te], y.loc[tr, COT_NHAN_3_LOP], y.loc[te, COT_NHAN_3_LOP]
    for ten, cfg in danh_sach_phan_loai().items():
        if NHANH:
            cfg["n_iter"] = 2
        t0 = time.time()
        tim, _ = toi_uu_tham_so(X_tr, y_tr, cfg, "phan_loai")
        mo_hinh = tim.best_estimator_
        if ten == "SVM":
            mo_hinh = bat_xac_suat_svm(mo_hinh, X_tr, y_tr)
        kq = danh_gia_phan_loai(mo_hinh, X_te, y_te)
        ghi(ten, "phan_loai", pb, tim, kq, cfg, time.time() - t0)
        print(f"[{pb}] {ten:<13} CV F1 {tim.best_score_:.3f} | Test: acc {kq['accuracy']:.3f} | "
              f"F1 macro {kq['f1_macro']:.3f} | Recall Dropout {kq['recall_dropout']:.3f} | "
              f"AUC {kq['roc_auc_ovr_macro']:.3f} | {time.time() - t0:.0f}s")
        imp = tinh_tam_quan_trong(mo_hinh, X_te, y_te, "phan_loai", n_repeats=3 if NHANH else 10)
        imp.insert(0, "model", ten + "_tuned"); imp.insert(0, "version", pb)
        bang_quan_trong["phan_loai"].append(imp)
        g = tinh_tam_quan_trong_nhom(mo_hinh, X_te, y_te, "phan_loai", n_repeats=3 if NHANH else 10)
        g.insert(0, "model", ten + "_tuned"); g.insert(0, "version", pb)
        bang_nhom["phan_loai"].append(g)

# ====================================================================== HỒI QUY
print("\n" + "=" * 70, "\nHỒI QUY ĐIỂM HỌC KỲ 2 (chỉ sinh viên có điểm HK2 > 0)\n", "=" * 70, sep="")
for pb in ["A", "B"]:
    X, y, chia = doc_du_lieu_sach(pb)
    co = (y[COT_CO_DIEM_HK2] == 1).values
    tr, te = ((chia == "train").values & co), ((chia == "test").values & co)
    X_tr, X_te, y_tr, y_te = X[tr], X[te], y.loc[tr, COT_DIEM_HK2], y.loc[te, COT_DIEM_HK2]
    for ten, cfg in danh_sach_hoi_quy().items():
        if NHANH:
            cfg["n_iter"] = 2
        t0 = time.time()
        tim, _ = toi_uu_tham_so(X_tr, y_tr, cfg, "hoi_quy")
        kq = danh_gia_hoi_quy(tim.best_estimator_, X_te, y_te)
        ghi(ten, "hoi_quy", pb, tim, kq, cfg, time.time() - t0)
        print(f"[{pb}] {ten:<17} CV RMSE {-tim.best_score_:.3f} | Test: MAE {kq['mae']:.3f} | "
              f"RMSE {kq['rmse']:.3f} | R2 {kq['r2']:.3f} | {time.time() - t0:.0f}s")
        imp = tinh_tam_quan_trong(tim.best_estimator_, X_te, y_te, "hoi_quy", n_repeats=3 if NHANH else 10)
        imp.insert(0, "model", ten + "_tuned"); imp.insert(0, "version", pb)
        bang_quan_trong["hoi_quy"].append(imp)
        g = tinh_tam_quan_trong_nhom(tim.best_estimator_, X_te, y_te, "hoi_quy", n_repeats=3 if NHANH else 10)
        g.insert(0, "model", ten + "_tuned"); g.insert(0, "version", pb)
        bang_nhom["hoi_quy"].append(g)

# ====================================================================== XUẤT FILE
pd.DataFrame(bang_tham_so).to_csv(os.path.join(THU_MUC_KQ, "NV5_tham_so_tot_nhat.csv"),
                                  index=False, encoding="utf-8-sig")
for bt, ds in bang_quan_trong.items():
    pd.concat(ds).to_csv(os.path.join(THU_MUC_KQ, f"NV5_tam_quan_trong_{bt}.csv"),
                         index=False, encoding="utf-8-sig")


for bt, ds in bang_nhom.items():
    pd.concat(ds).to_csv(os.path.join(THU_MUC_KQ, f"NV5_tam_quan_trong_nhom_{bt}.csv"),
                         index=False, encoding="utf-8-sig")


def ve_nhom(bt, mo_hinh, cot, nhan_x, ten_hinh):
    d = pd.concat(bang_nhom[bt]); d = d[d.model == mo_hinh]
    thu_tu = d[d.version == "B"].sort_values(cot)["nhom"].tolist()
    nhom_a = [n for n in thu_tu if n not in d[d.version == "A"]["nhom"].tolist()]
    fig, ax = plt.subplots(figsize=(9, 4.8)); h = 0.38
    for i, (pb, mau) in enumerate([("A", "#2b6cb0"), ("B", "#dd6b20")]):
        s = d[d.version == pb].set_index("nhom").reindex(thu_tu)
        ax.barh([j + (i - 0.5) * h for j in range(len(thu_tu))], s[cot].fillna(0), h, label=f"Phiên bản {pb}", color=mau)
    ax.set_yticks(range(len(thu_tu))); ax.set_yticklabels(thu_tu, fontsize=8)
    ax.set_xlabel(nhan_x); ax.legend(); ax.set_title(f"{mo_hinh} – mức ảnh hưởng theo nhóm yếu tố (A vs B)")
    fig.tight_layout(); fig.savefig(os.path.join(THU_MUC_HINH, ten_hinh), dpi=130); plt.close(fig)


def ve(bt, mo_hinh, cot, nhan_x, ten_hinh, top=10):
    d = pd.concat(bang_quan_trong[bt])
    fig, truc = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, pb in zip(truc, ["A", "B"]):
        s = d[(d.version == pb) & (d.model == mo_hinh)].nlargest(top, cot).iloc[::-1]
        ax.barh(s.dac_trung, s[cot], xerr=s[cot.replace("_mean", "_std")], color="#2b6cb0" if pb == "A" else "#dd6b20")
        ax.set_title(f"Phiên bản {pb}"); ax.set_xlabel(nhan_x); ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(f"{mo_hinh} – top {top} yếu tố ảnh hưởng"); fig.tight_layout()
    fig.savefig(os.path.join(THU_MUC_HINH, ten_hinh), dpi=130); plt.close(fig)


ve("phan_loai", "RandomForest_tuned", "f1_macro_giam_mean", "Giảm macro-F1 khi xáo trộn", "NV5_tqt_phan_loai_RF_f1.png")
ve("phan_loai", "RandomForest_tuned", "recall_dropout_giam_mean", "Giảm Recall Dropout khi xáo trộn", "NV5_tqt_phan_loai_RF_recall_dropout.png")
ve("hoi_quy", "RandomForest_tuned", "r2_giam_mean", "Giảm R² khi xáo trộn", "NV5_tqt_hoi_quy_RF.png")

for mh, tag in [("RandomForest_tuned", "RF"), ("XGBoost_tuned", "XGB")]:
    ve_nhom("phan_loai", mh, "recall_dropout_giam_mean", "Giảm Recall Dropout khi xáo trộn cả nhóm", f"NV5_nhom_phan_loai_{tag}_recall_dropout.png")
    ve_nhom("phan_loai", mh, "f1_macro_giam_mean", "Giảm macro-F1 khi xáo trộn cả nhóm", f"NV5_nhom_phan_loai_{tag}_f1.png")
    ve_nhom("hoi_quy", mh, "r2_giam_mean", "Giảm R² khi xáo trộn cả nhóm", f"NV5_nhom_hoi_quy_{tag}.png")
ve("phan_loai", "XGBoost_tuned", "f1_macro_giam_mean", "Giảm macro-F1 khi xáo trộn", "NV5_tqt_phan_loai_XGB_f1.png")
ve("hoi_quy", "XGBoost_tuned", "r2_giam_mean", "Giảm R² khi xáo trộn", "NV5_tqt_hoi_quy_XGB.png")

print("\nTop 8 yếu tố ảnh hưởng đến nguy cơ bỏ học (RF, giảm Recall Dropout):")
d = pd.concat(bang_quan_trong["phan_loai"])
for pb in ["A", "B"]:
    s = d[(d.version == pb) & (d.model == "RandomForest_tuned")].nlargest(8, "recall_dropout_giam_mean")
    print(f"  {pb}:", "; ".join(f"{r.dac_trung} ({r.recall_dropout_giam_mean:.3f})" for r in s.itertuples()))
print("\nHoàn tất Nhiệm vụ 5. Kết quả:", os.path.join(THU_MUC_KQ, FILE_KQ))
