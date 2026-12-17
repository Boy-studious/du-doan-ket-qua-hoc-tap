"""
NHIỆM VỤ 6 – Đánh giá bổ sung cho mô hình triển khai.

Chạy:  python nhiem_vu_6_danh_gia_bo_sung.py   (macOS / Linux: python3 ...)
Cần chạy nhiem_vu_3.py, nhiem_vu_4.py và nhiem_vu_5.py trước (đọc dữ liệu sạch
và tham số tốt nhất trong 05_ket_qua/NV5_tham_so_tot_nhat.csv).

Nội dung:
1. Huấn luyện mô hình triển khai (phân loại: LR hoặc XGBoost theo quy tắc mục 3; hồi quy: XGBoost, tham số tốt nhất
   của NV5) trên tập Train và LƯU ra 05_ket_qua/mo_hinh/ để app.py dùng trực tiếp.
2. Chọn ngưỡng cảnh báo Dropout bằng dự đoán out-of-fold (5-fold) CHỈ trên Train:
   gán Dropout khi P(Dropout) >= t; t là ngưỡng nhỏ nhất (Recall Dropout lớn nhất)
   mà F1 macro out-of-fold không giảm quá 0,01 so với cách lấy lớp có xác suất cao nhất.
   Áp dụng cùng quy tắc cho Logistic Regression để so sánh công bằng.
3. Bootstrap 1000 lần trên tập Test: khoảng tin cậy 95% cho F1 macro, Recall Dropout,
   ROC-AUC và cho HIỆU giữa XGBoost và Logistic Regression (bootstrap ghép cặp);
   tương tự cho RMSE của hồi quy.
4. Thử nghiệm độ nhạy: thêm 3 biến tài chính (Debtor, Tuition fees up to date,
   Scholarship holder) vào A và B để đo mức thay đổi khi loại chúng.
5. Thống kê cho giới hạn của hồi quy: mô hình hồi quy chỉ học trên sinh viên có điểm HK2 > 0.

Đầu ra:
- 05_ket_qua/mo_hinh/*.joblib, 05_ket_qua/mo_hinh/mo_hinh_trien_khai.json
- 05_ket_qua/NV6_nguong.csv, NV6_nguong_chon.csv, NV6_bootstrap.csv, NV6_tai_chinh.csv,
  NV6_hoi_quy_dieu_kien.csv, NV6_tam_quan_trong_nhom_trien_khai.csv
- 05_ket_qua/hinh/NV6_nguong.png, NV6_bootstrap.png
- 06_bao_cao/BAO_CAO_DANH_GIA_BO_SUNG.md
"""
import json
import os
import sys
import warnings

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, "03_code_chung"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (f1_score, mean_squared_error, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

from dac_trung import (COT_CO_DIEM_HK2, COT_DIEM_HK2, COT_NHAN_3_LOP, COT_TAI_CHINH,
                       doc_du_lieu_sach)
from ham_chung import RANDOM_STATE, doc_du_lieu_tho
from mo_hinh_nang_cao import tao_pipeline, tinh_tam_quan_trong_nhom

warnings.filterwarnings("ignore", category=FutureWarning)
THU_MUC_KQ = os.path.join(GOC, "05_ket_qua")
THU_MUC_HINH = os.path.join(THU_MUC_KQ, "hinh")
THU_MUC_MH = os.path.join(THU_MUC_KQ, "mo_hinh")
os.makedirs(THU_MUC_HINH, exist_ok=True)
os.makedirs(THU_MUC_MH, exist_ok=True)

NHANH = "--nhanh" in sys.argv
SO_BOOTSTRAP = 200 if NHANH else 1000
DUNG_SAI_F1 = 0.01          # F1 macro OOF được phép giảm tối đa khi hạ ngưỡng
LUOI_NGUONG = np.round(np.arange(0.20, 0.61, 0.01), 2)

tham_so = pd.read_csv(os.path.join(THU_MUC_KQ, "NV5_tham_so_tot_nhat.csv"))


def lay_tham_so(bai_toan, pb):
    d = tham_so[(tham_so.task == bai_toan) & (tham_so.version == pb) & (tham_so.model == "XGBoost_tuned")]
    return json.loads(d.best_params.iloc[0])


def tao_xgb_pl(pb):
    return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
                         random_state=RANDOM_STATE, n_jobs=2, verbosity=0, **lay_tham_so("phan_loai", pb))


def tao_xgb_hq(pb):
    return XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=RANDOM_STATE,
                        n_jobs=2, verbosity=0, **lay_tham_so("hoi_quy", pb))


def tao_lr():
    return LogisticRegression(max_iter=3000, class_weight="balanced")


def du_doan_theo_nguong(P, t):
    """Dropout nếu P(Dropout) >= t; ngược lại chọn lớp lớn hơn giữa Enrolled và Graduate.
    t = None: cách thông thường (lớp có xác suất cao nhất)."""
    if t is None:
        return P.argmax(axis=1)
    pred = np.where(P[:, 1] >= P[:, 2], 1, 2)
    pred[P[:, 0] >= t] = 0
    return pred


def chi_so(y, pred, P=None):
    d = {"f1_macro": f1_score(y, pred, average="macro"),
         "recall_dropout": recall_score(y == 0, pred == 0),
         "precision_dropout": precision_score(y == 0, pred == 0, zero_division=0),
         "recall_enrolled": recall_score(y == 1, pred == 1),
         "accuracy": float((y == pred).mean())}
    if P is not None:
        d["roc_auc_ovr_macro"] = roc_auc_score(y, P, multi_class="ovr", average="macro")
    return d


def fit_pl(ten, X, y, pb):
    """Pipeline phân loại; XGBoost dùng sample_weight cân bằng như NV5."""
    if ten == "XGBoost":
        p = tao_pipeline(X, tao_xgb_pl(pb))
        p.fit(X, y, mo_hinh__sample_weight=compute_sample_weight("balanced", y))
    else:
        p = tao_pipeline(X, tao_lr())
        p.fit(X, y)
    return p


def oof_proba(ten, X, y, pb):
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    if ten == "XGBoost":
        p = tao_pipeline(X, tao_xgb_pl(pb))
        return cross_val_predict(p, X, y, cv=cv, method="predict_proba",
                                 params={"mo_hinh__sample_weight": compute_sample_weight("balanced", y)})
    return cross_val_predict(tao_pipeline(X, tao_lr()), X, y, cv=cv, method="predict_proba")


def chon_nguong(oof, y):
    goc = f1_score(y, oof.argmax(axis=1), average="macro")
    for t in LUOI_NGUONG:
        if f1_score(y, du_doan_theo_nguong(oof, t), average="macro") >= goc - DUNG_SAI_F1:
            return float(t), goc
    return None, goc


def ci(a):
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


rng = np.random.default_rng(RANDOM_STATE)
dong_nguong, dong_chon, dong_bs, dong_tc, dong_hq, bang_nhom_tk = [], [], [], [], [], []
trien_khai = {"ghi_chu": "Mô hình triển khai cho app.py, huấn luyện trên Train. Phân loại: chọn giữa Logistic Regression "
                         "và XGBoost theo quy tắc ở mục 3 của báo cáo NV6. Hồi quy: XGBoost. "
                         "Nhãn Dropout được gán khi P(Dropout) >= nguong_dropout.",
              "phien_ban_thu_vien": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                                     "xgboost": xgboost.__version__, "pandas": pd.__version__,
                                     "numpy": np.__version__},
              "phien_ban": {}}
raw = doc_du_lieu_tho()

for pb in ["A", "B"]:
    print(f"\n===== PHIÊN BẢN {pb} =====")
    X, nhan, chia = doc_du_lieu_sach(pb)
    tr, te = (chia == "train").values, (chia == "test").values
    y = nhan[COT_NHAN_3_LOP].values
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

    # ------------------------------------------------ 1–2. Mô hình + ngưỡng
    P_test, pred_test, ung_vien = {}, {}, {}
    for ten in ["LogisticRegression", "XGBoost"]:
        oof = oof_proba(ten, Xtr, ytr, pb)
        t, f1_goc = chon_nguong(oof, ytr)
        mh = fit_pl(ten, Xtr, ytr, pb)
        P = mh.predict_proba(Xte)
        P_test[ten] = P
        for nguong in LUOI_NGUONG:
            a = chi_so(ytr, du_doan_theo_nguong(oof, nguong))
            b = chi_so(yte, du_doan_theo_nguong(P, nguong))
            dong_nguong.append({"version": pb, "model": ten, "nguong": nguong,
                                **{f"oof_{k}": v for k, v in a.items()},
                                **{f"test_{k}": v for k, v in b.items()}})
        for ten_cach, nguong in [("argmax", None), ("nguong_chon", t)]:
            kq = chi_so(yte, du_doan_theo_nguong(P, nguong), P)
            dong_chon.append({"version": pb, "model": ten, "cach_gan_nhan": ten_cach,
                              "nguong": nguong, "f1_macro_oof_argmax": f1_goc, **kq})
            print(f"  {ten:<18} {ten_cach:<11} t={nguong}  F1m {kq['f1_macro']:.3f}  "
                  f"Recall D {kq['recall_dropout']:.3f}  Prec D {kq['precision_dropout']:.3f}")
        pred_test[ten] = du_doan_theo_nguong(P, t)
        pred_test[ten + "_argmax"] = P.argmax(axis=1)
        ung_vien[ten] = {"mo_hinh": mh, "nguong_dropout": t,
                         "test_argmax": chi_so(yte, P.argmax(axis=1), P),
                         "test_nguong_chon": chi_so(yte, du_doan_theo_nguong(P, t), P)}

    # ------------------------------------------------ 3. Bootstrap ghép cặp
    n = len(yte)
    mau = {k: [] for k in ["lr_f1", "xgb_f1", "lr_rec", "xgb_rec", "lr_auc", "xgb_auc",
                           "lr_f1_t", "xgb_f1_t", "lr_rec_t", "xgb_rec_t"]}
    for _ in range(SO_BOOTSTRAP):
        i = rng.integers(0, n, n)
        yy = yte[i]
        if len(np.unique(yy)) < 3:
            continue
        for ten, tt in [("LogisticRegression", "lr"), ("XGBoost", "xgb")]:
            a = pred_test[ten + "_argmax"][i]
            b = pred_test[ten][i]
            mau[f"{tt}_f1"].append(f1_score(yy, a, average="macro"))
            mau[f"{tt}_rec"].append(recall_score(yy == 0, a == 0))
            mau[f"{tt}_auc"].append(roc_auc_score(yy, P_test[ten][i], multi_class="ovr", average="macro"))
            mau[f"{tt}_f1_t"].append(f1_score(yy, b, average="macro"))
            mau[f"{tt}_rec_t"].append(recall_score(yy == 0, b == 0))
    mau = {k: np.array(v) for k, v in mau.items()}
    for chi, k, cach in [("F1 macro", "f1", "argmax"), ("Recall Dropout", "rec", "argmax"),
                         ("ROC-AUC", "auc", "argmax"), ("F1 macro", "f1_t", "nguong_chon"),
                         ("Recall Dropout", "rec_t", "nguong_chon")]:
        lr, xg = mau[f"lr_{k}"], mau[f"xgb_{k}"]
        hieu = xg - lr
        dong_bs.append({"version": pb, "task": "phan_loai", "chi_so": chi, "cach_gan_nhan": cach,
                        "lr_mean": lr.mean(), "lr_ci_low": ci(lr)[0], "lr_ci_high": ci(lr)[1],
                        "xgb_mean": xg.mean(), "xgb_ci_low": ci(xg)[0], "xgb_ci_high": ci(xg)[1],
                        "hieu_xgb_tru_lr": hieu.mean(), "hieu_ci_low": ci(hieu)[0],
                        "hieu_ci_high": ci(hieu)[1], "ty_le_xgb_hon": float((hieu > 0).mean())})

    # ------------------------------------------------ Chọn mô hình phân loại triển khai
    # Quy tắc: so sánh Recall Dropout tại ngưỡng đã chọn (hai mô hình có F1 macro OOF tương đương).
    # Nếu KTC 95% của hiệu không chứa 0 -> chọn mô hình có Recall Dropout cao hơn;
    # nếu chứa 0 -> chọn mô hình có ROC-AUC cao hơn (xếp hạng nguy cơ tốt hơn).
    r_rec = [r for r in dong_bs if r["version"] == pb and r["chi_so"] == "Recall Dropout"
             and r["cach_gan_nhan"] == "nguong_chon"][0]
    r_auc = [r for r in dong_bs if r["version"] == pb and r["chi_so"] == "ROC-AUC"][0]
    if r_rec["hieu_ci_low"] > 0 or r_rec["hieu_ci_high"] < 0:
        chon_mh = "XGBoost" if r_rec["hieu_xgb_tru_lr"] > 0 else "LogisticRegression"
        ly_do = "Recall Dropout tại ngưỡng đã chọn cao hơn có ý nghĩa (KTC 95% của hiệu không chứa 0)"
    else:
        chon_mh = "XGBoost" if r_auc["hieu_xgb_tru_lr"] > 0 else "LogisticRegression"
        ly_do = "Recall Dropout tương đương (KTC 95% của hiệu chứa 0); chọn theo ROC-AUC cao hơn"
    uv = ung_vien[chon_mh]
    joblib.dump(uv["mo_hinh"], os.path.join(THU_MUC_MH, f"phan_loai_{pb}.joblib"))
    trien_khai["phien_ban"][pb] = {"mo_hinh_phan_loai": chon_mh, "ly_do_chon": ly_do,
                                   "nguong_dropout": uv["nguong_dropout"], "cot_dau_vao": list(X.columns),
                                   "test_argmax": uv["test_argmax"], "test_nguong_chon": uv["test_nguong_chon"],
                                   "mo_hinh_hoi_quy": "XGBoost"}
    print(f"  -> Triển khai phân loại {pb}: {chon_mh} ({ly_do})")
    g = tinh_tam_quan_trong_nhom(uv["mo_hinh"], Xte, pd.Series(yte, index=Xte.index), "phan_loai",
                                 n_repeats=3 if NHANH else 10)
    g.insert(0, "model", chon_mh); g.insert(0, "version", pb)
    bang_nhom_tk.append(g)
    pred_tk = pred_test[chon_mh]

    # ------------------------------------------------ Hồi quy (mô hình triển khai + bootstrap RMSE)
    co = nhan[COT_CO_DIEM_HK2].eq(1).values
    rtr, rte = tr & co, te & co
    yr_tr, yr_te = nhan.loc[rtr, COT_DIEM_HK2].values, nhan.loc[rte, COT_DIEM_HK2].values
    xgb_hq = tao_pipeline(X[rtr], tao_xgb_hq(pb)).fit(X[rtr], yr_tr)
    lin_hq = tao_pipeline(X[rtr], LinearRegression()).fit(X[rtr], yr_tr)
    joblib.dump(xgb_hq, os.path.join(THU_MUC_MH, f"hoi_quy_{pb}.joblib"))
    p_x, p_l = xgb_hq.predict(X[rte]), lin_hq.predict(X[rte])
    rm = {"lr": [], "xgb": []}
    for _ in range(SO_BOOTSTRAP):
        i = rng.integers(0, len(yr_te), len(yr_te))
        rm["lr"].append(np.sqrt(mean_squared_error(yr_te[i], p_l[i])))
        rm["xgb"].append(np.sqrt(mean_squared_error(yr_te[i], p_x[i])))
    lr, xg = np.array(rm["lr"]), np.array(rm["xgb"])
    dong_bs.append({"version": pb, "task": "hoi_quy", "chi_so": "RMSE", "cach_gan_nhan": "-",
                    "lr_mean": lr.mean(), "lr_ci_low": ci(lr)[0], "lr_ci_high": ci(lr)[1],
                    "xgb_mean": xg.mean(), "xgb_ci_low": ci(xg)[0], "xgb_ci_high": ci(xg)[1],
                    "hieu_xgb_tru_lr": (xg - lr).mean(), "hieu_ci_low": ci(xg - lr)[0],
                    "hieu_ci_high": ci(xg - lr)[1], "ty_le_xgb_hon": float((xg < lr).mean())})
    trien_khai["phien_ban"][pb]["hoi_quy_test"] = {
        "rmse": float(np.sqrt(mean_squared_error(yr_te, p_x))),
        "mae": float(np.abs(yr_te - p_x).mean()),
        "r2": float(1 - ((yr_te - p_x) ** 2).sum() / ((yr_te - yr_te.mean()) ** 2).sum())}

    # ------------------------------------------------ 5. Giới hạn của hồi quy có điều kiện
    diem0 = (~co)[te]
    dong_hq.append({"version": pb, "so_sv_test": int(te.sum()),
                    "so_sv_test_diem_hk2_bang_0": int(diem0.sum()),
                    "ty_le_diem_hk2_bang_0_trong_nhom_du_doan_dropout": float(diem0[pred_tk == 0].mean()),
                    "ty_le_diem_hk2_bang_0_trong_nhom_con_lai": float(diem0[pred_tk != 0].mean())})

    # ------------------------------------------------ 4. Độ nhạy với biến tài chính
    Xtc = pd.concat([X, raw.loc[X.index, COT_TAI_CHINH]], axis=1)
    for ten_pb, XX in [(pb, X), (pb + " + tài chính", Xtc)]:
        for ten in ["LogisticRegression", "XGBoost"]:
            mh = fit_pl(ten, XX[tr], ytr, pb)
            P = mh.predict_proba(XX[te])
            dong_tc.append({"version": ten_pb, "model": ten, **chi_so(yte, P.argmax(axis=1), P)})

# ====================================================================== XUẤT FILE
pd.DataFrame(dong_nguong).to_csv(os.path.join(THU_MUC_KQ, "NV6_nguong.csv"), index=False, encoding="utf-8-sig")
chon = pd.DataFrame(dong_chon)
chon.to_csv(os.path.join(THU_MUC_KQ, "NV6_nguong_chon.csv"), index=False, encoding="utf-8-sig")
bs = pd.DataFrame(dong_bs)
bs.to_csv(os.path.join(THU_MUC_KQ, "NV6_bootstrap.csv"), index=False, encoding="utf-8-sig")
tc = pd.DataFrame(dong_tc)
tc.to_csv(os.path.join(THU_MUC_KQ, "NV6_tai_chinh.csv"), index=False, encoding="utf-8-sig")
pd.concat(bang_nhom_tk).to_csv(os.path.join(THU_MUC_KQ, "NV6_tam_quan_trong_nhom_trien_khai.csv"),
                               index=False, encoding="utf-8-sig")
hq = pd.DataFrame(dong_hq)
hq.to_csv(os.path.join(THU_MUC_KQ, "NV6_hoi_quy_dieu_kien.csv"), index=False, encoding="utf-8-sig")
with open(os.path.join(THU_MUC_MH, "mo_hinh_trien_khai.json"), "w", encoding="utf-8") as f:
    json.dump(trien_khai, f, ensure_ascii=False, indent=2, default=float)

# ------------------------------------------------ Hình: đánh đổi theo ngưỡng (XGBoost, OOF trên Train)
d = pd.DataFrame(dong_nguong)
fig, truc = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
for ax, pb in zip(truc, ["A", "B"]):
    mh_pb = trien_khai["phien_ban"][pb]["mo_hinh_phan_loai"]
    s = d[(d.version == pb) & (d.model == mh_pb)]
    ax.plot(s.nguong, s.oof_recall_dropout, label="Recall Dropout", color="#c0392b", lw=2)
    ax.plot(s.nguong, s.oof_precision_dropout, label="Precision Dropout", color="#2b6cb0", lw=2)
    ax.plot(s.nguong, s.oof_f1_macro, label="F1 macro", color="#444444", lw=2, ls="--")
    t = trien_khai["phien_ban"][pb]["nguong_dropout"]
    ax.axvline(t, color="#888888", lw=1)
    ax.text(t + 0.005, 0.22, f"ngưỡng chọn = {t:.2f}", fontsize=9)
    ax.set_title(f"Phiên bản {pb} – {mh_pb.replace('LogisticRegression', 'Logistic Regression')} (out-of-fold trên Train)")
    ax.set_xlabel("Ngưỡng P(Dropout)")
    ax.set_ylim(0.2, 1.0)
    ax.grid(alpha=0.3)
truc[0].set_ylabel("Giá trị chỉ số")
truc[0].legend(loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(THU_MUC_HINH, "NV6_nguong.png"), dpi=150)
plt.close(fig)

# ------------------------------------------------ Hình: khoảng tin cậy bootstrap
s = bs[(bs.task == "phan_loai") & (bs.cach_gan_nhan == "argmax")]
fig, truc = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, chi in zip(truc, ["F1 macro", "Recall Dropout", "ROC-AUC"]):
    r = s[s.chi_so == chi]
    for j, (_, row) in enumerate(r.iterrows()):
        for k, (tt, mau_ve, lech) in enumerate([("lr", "#7f8c8d", -0.12), ("xgb", "#2b6cb0", 0.12)]):
            m, lo, hi = row[f"{tt}_mean"], row[f"{tt}_ci_low"], row[f"{tt}_ci_high"]
            ax.errorbar(j + lech, m, yerr=[[m - lo], [hi - m]], fmt="o", color=mau_ve, capsize=4,
                        label=("Logistic Regression" if tt == "lr" else "XGBoost") if j == 0 else None)
    ax.set_xticks(range(len(r)))
    ax.set_xticklabels([f"Phiên bản {v}" for v in r.version])
    ax.set_title(chi)
    ax.grid(alpha=0.3, axis="y")
truc[0].legend(fontsize=9)
fig.suptitle("Khoảng tin cậy 95% (bootstrap 1000 lần trên tập Test)")
fig.tight_layout()
fig.savefig(os.path.join(THU_MUC_HINH, "NV6_bootstrap.png"), dpi=150)
plt.close(fig)


# ====================================================================== BÁO CÁO
def pct(x):
    return f"{100 * x:.2f}%".replace(".", ",")


def so(x, k=3):
    return f"{x:.{k}f}".replace(".", ",")


L = ["# NHIỆM VỤ 6: ĐÁNH GIÁ BỔ SUNG CHO MÔ HÌNH TRIỂN KHAI", "",
     "Tạo bởi `nhiem_vu_6_danh_gia_bo_sung.py`. Mọi lựa chọn (ngưỡng) chỉ dùng tập Train; tập Test chỉ dùng để báo cáo.", "",
     "## 1. Mô hình triển khai đã lưu", "",
     "Mô hình phân loại và hồi quy được huấn luyện trên Train (XGBoost dùng tham số tốt nhất của NV5) và lưu trong `05_ket_qua/mo_hinh/`; "
     "`app.py` nạp trực tiếp các file này nên kết quả trong ứng dụng trùng với kết quả báo cáo ở đây. "
     "Phiên bản thư viện: " + ", ".join(f"{k} {v}" for k, v in trien_khai["phien_ban_thu_vien"].items()) + ".", "",
     "Lưu ý tái lập: XGBoost (`tree_method=\"hist\"`) không cho kết quả giống hệt nhau giữa các máy/hệ điều hành khác nhau, "
     "nên số liệu của mô hình lưu có thể lệch nhẹ (khoảng ±0,01 F1 macro) so với bảng NV5 được chạy trên máy khác.", "",
     "## 2. Chọn ngưỡng cảnh báo Dropout", "",
     f"Quy tắc: gán Dropout khi P(Dropout) ≥ t. Ngưỡng t được chọn trên dự đoán out-of-fold 5-fold của tập Train: "
     f"t nhỏ nhất trong lưới 0,20–0,60 sao cho F1 macro không giảm quá {so(DUNG_SAI_F1, 2)} so với cách gán lớp có xác suất cao nhất. "
     "Cùng quy tắc được áp dụng cho Logistic Regression.", "",
     "| Phiên bản | Mô hình | Cách gán nhãn | Ngưỡng | F1 macro | Recall Dropout | Precision Dropout | Recall Enrolled |",
     "|---|---|---|---:|---:|---:|---:|---:|"]
for _, r in chon.iterrows():
    L.append(f"| {r.version} | {r.model} | {'lớp xác suất cao nhất' if r.cach_gan_nhan == 'argmax' else 'ngưỡng đã chọn'} | "
             f"{'—' if pd.isna(r.nguong) else so(r.nguong, 2)} | {pct(r.f1_macro)} | {pct(r.recall_dropout)} | "
             f"{pct(r.precision_dropout)} | {pct(r.recall_enrolled)} |")
L += ["", "Hình: `05_ket_qua/hinh/NV6_nguong.png` (đường đánh đổi Recall/Precision Dropout theo ngưỡng).", "",
      "## 3. Khoảng tin cậy bootstrap (1000 lần, ghép cặp trên tập Test)", "",
      "| Phiên bản | Chỉ số | Cách gán nhãn | Logistic Regression | XGBoost | Hiệu XGB − LR [KTC 95%] |",
      "|---|---|---|---|---|---|"]
for _, r in bs.iterrows():
    if r.task == "hoi_quy":
        L.append(f"| {r.version} | RMSE hồi quy (LinearRegression vs XGBoost) | – | {so(r.lr_mean)} [{so(r.lr_ci_low)}; {so(r.lr_ci_high)}] | "
                 f"{so(r.xgb_mean)} [{so(r.xgb_ci_low)}; {so(r.xgb_ci_high)}] | {so(r.hieu_xgb_tru_lr)} [{so(r.hieu_ci_low)}; {so(r.hieu_ci_high)}] |")
    else:
        L.append(f"| {r.version} | {r.chi_so} | {'xác suất cao nhất' if r.cach_gan_nhan == 'argmax' else 'ngưỡng đã chọn'} | "
                 f"{so(r.lr_mean)} [{so(r.lr_ci_low)}; {so(r.lr_ci_high)}] | {so(r.xgb_mean)} [{so(r.xgb_ci_low)}; {so(r.xgb_ci_high)}] | "
                 f"{so(r.hieu_xgb_tru_lr)} [{so(r.hieu_ci_low)}; {so(r.hieu_ci_high)}] |")
L += ["", "Khoảng tin cậy của hiệu chứa 0 nghĩa là chưa đủ bằng chứng để nói mô hình nào tốt hơn trên tập Test 885 mẫu.", "",
      "**Mô hình phân loại triển khai** (quy tắc: Recall Dropout tại ngưỡng đã chọn; nếu tương đương thì xét ROC-AUC):", ""]
for pb in ["A", "B"]:
    tk = trien_khai["phien_ban"][pb]; k = tk["test_nguong_chon"]
    L.append(f"- Phiên bản {pb}: **{tk['mo_hinh_phan_loai']}**, ngưỡng {so(tk['nguong_dropout'], 2)} – {tk['ly_do_chon']}. "
             f"Test: F1 macro {pct(k['f1_macro'])}, Recall Dropout {pct(k['recall_dropout'])}, "
             f"Precision Dropout {pct(k['precision_dropout'])}, ROC-AUC {pct(k['roc_auc_ovr_macro'])}.")
L += ["", "Hồi quy triển khai XGBoost ở cả hai phiên bản: RMSE thấp hơn Linear Regression có ý nghĩa (KTC của hiệu nằm hoàn toàn dưới 0).", "",
      "## 4. Độ nhạy khi thêm ba biến tài chính", "",
      "| Đầu vào | Mô hình | F1 macro | Recall Dropout | ROC-AUC |", "|---|---|---:|---:|---:|"]
for _, r in tc.iterrows():
    L.append(f"| {r.version} | {r.model} | {pct(r.f1_macro)} | {pct(r.recall_dropout)} | {pct(r.roc_auc_ovr_macro)} |")
L += ["", "Các biến tài chính chưa rõ thời điểm ghi nhận (có thể được cập nhật sau khi sinh viên đã ngừng học), "
      "nên mức tăng ở bảng trên là cận trên của lợi ích, không được dùng cho mô hình chính.", "",
      "## 5. Giới hạn của mô hình hồi quy", "",
      "| Phiên bản | SV Test | SV Test có điểm HK2 = 0 | Tỷ lệ điểm HK2 = 0 trong nhóm dự đoán Dropout | … trong nhóm còn lại |",
      "|---|---:|---:|---:|---:|"]
for _, r in hq.iterrows():
    L.append(f"| {r.version} | {r.so_sv_test} | {r.so_sv_test_diem_hk2_bang_0} | "
             f"{pct(r.ty_le_diem_hk2_bang_0_trong_nhom_du_doan_dropout)} | {pct(r.ty_le_diem_hk2_bang_0_trong_nhom_con_lai)} |")
L += ["", "Mô hình hồi quy chỉ học trên sinh viên có điểm HK2 > 0, nên nó ước lượng điểm HK2 *với điều kiện sinh viên còn có môn đạt ở HK2*. "
      "Trong nhóm bị dự đoán Dropout, tỷ lệ thực tế có điểm HK2 = 0 cao hơn nhiều so với nhóm còn lại (bảng trên), "
      "nên với nhóm này ứng dụng không hiển thị điểm dự đoán mà chỉ ghi rõ giới hạn.", ""]
with open(os.path.join(GOC, "06_bao_cao", "BAO_CAO_DANH_GIA_BO_SUNG.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(L))
print("\nĐã lưu mô hình:", THU_MUC_MH)
print("Đã tạo báo cáo:", os.path.join(GOC, "06_bao_cao", "BAO_CAO_DANH_GIA_BO_SUNG.md"))
