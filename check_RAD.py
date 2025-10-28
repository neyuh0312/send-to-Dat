import os, glob, cv2, numpy as np
from statistics import median

# === CHỈNH THƯ MỤC ẢNH Ở ĐÂY ===
IMG_DIR      = r"C:\Users\Huyen\Desktop\runcode\Picture"  # thư mục ảnh đã ÉP 640×640
MAX_SAMPLES  = 100                      # lấy tối đa N ảnh để ước lượng
FORCE_RESIZE = True                     # True: resize về (640,640) nếu ảnh lệch
# ===============================

# --- Tham số khởi đầu cho contours (bạn có thể đổi) ---
INIT_AREA_MIN = 40.0   # px^2 – lọc nhiễu rất nhỏ
INIT_CIRC_MIN = 0.45   # 0.40–0.60: thấp giữ nhiều, cao lọc gắt
# ------------------------------------------------------

PREVIEW_OUT = "./radii_preview_640"

def enhance(gray):
    # tăng tương phản nhẹ để nổi biên bong bóng
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
    blur  = cv2.GaussianBlur(clahe, (3,3), 0)
    return blur

def find_candidate_contours(gray):
    # nhị phân thích nghi + làm sạch nhẹ
    thr = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 21, 5)
    thr = cv2.medianBlur(thr, 3)
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((3,3),np.uint8), 1)
    cnts = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    return cnts, thr

def robust_radii_from_contours(cnts, area_min=15.0, circ_min=0.5):
    radii = []
    keep_boxes = []
    for c in cnts:
        A = cv2.contourArea(c)
        if A < area_min:
            continue
        P = cv2.arcLength(c, True)
        if P <= 0:
            continue
        circularity = 4*np.pi*A/(P*P)  # 1.0 = tròn hoàn hảo
        if circularity < circ_min:
            continue
        r_eq = float(np.sqrt(A/np.pi))  # bán kính tương đương (px)
        radii.append(r_eq)
        x,y,w,h = cv2.boundingRect(c)
        keep_boxes.append((x,y,w,h))
    return radii, keep_boxes

def pct(arr, q):
    arr = np.asarray(arr, dtype=float)
    return float(np.percentile(arr, q)) if arr.size > 0 else 0.0

def main():
    os.makedirs(PREVIEW_OUT, exist_ok=True)

    exts = (".jpg",".jpeg",".png")
    imgs = []
    for e in exts:
        imgs += glob.glob(os.path.join(IMG_DIR, f"*{e}"))
    imgs = sorted(imgs)[:MAX_SAMPLES]
    if not imgs:
        print(f"❌ Không tìm thấy ảnh trong: {IMG_DIR}")
        return

    all_r = []
    for i, p in enumerate(imgs, 1):
        img = cv2.imread(p)
        if img is None: 
            continue
        if FORCE_RESIZE and (img.shape[1] != 640 or img.shape[0] != 640):
            img = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = enhance(gray)
        cnts, _ = find_candidate_contours(blur)

        radii, boxes = robust_radii_from_contours(
            cnts, area_min=INIT_AREA_MIN, circ_min=INIT_CIRC_MIN
        )
        all_r.extend(radii)

        # lưu preview thưa để kiểm tra (mỗi ~12 ảnh)
        if i % max(1, len(imgs)//12) == 0:
            vis = img.copy()
            for (x,y,w,h) in boxes:
                cv2.rectangle(vis, (x,y), (x+w,y+h), (0,255,0), 1)
            base = os.path.splitext(os.path.basename(p))[0]
            cv2.imwrite(os.path.join(PREVIEW_OUT, f"{base}_preview.jpg"), vis)

        if i % 20 == 0:
            print(f"...{i}/{len(imgs)} ảnh, tổng mẫu r={len(all_r)}")

    if len(all_r) == 0:
        print("❌ Không ước lượng được bán kính. Hãy thử:")
        print("   - Giảm INIT_CIRC_MIN (vd 0.40)")
        print("   - Giảm INIT_AREA_MIN (vd 20) nếu bong bóng rất nhỏ")
        return

    all_r = np.array(all_r, dtype=float)
    r_min, r_max = np.min(all_r), np.max(all_r)
    r_med = median(all_r.tolist())
    r_p10, r_p90 = pct(all_r,10), pct(all_r,90)

    # Gợi ý cho Hough (trên ảnh ÉP 640×640)
    min_rad = max(2, int(np.floor(r_p10*0.8)))
    max_rad =       int(np.ceil (r_p90*1.2))

    # Gợi ý cho contours (điểm khởi đầu), lấy theo r_med
    area_min_suggest = int(np.clip(0.5*np.pi*(max(r_med,2)**2), 10, 5000))
    circ_min_suggest = INIT_CIRC_MIN  # bạn tinh chỉnh theo preview

    print("===== ƯỚC LƯỢNG BÁN KÍNH (trên ảnh ép 640×640) =====")
    print(f"Số bong bóng mẫu: {len(all_r)}  (trên {len(imgs)} ảnh)")
    print(f"Min: {r_min:.1f}   Med: {r_med:.1f}   Max: {r_max:.1f}")
    print(f"P10: {r_p10:.1f}   P90: {r_p90:.1f}")
    print("----------------------------------------------------")
    print("👉 Gợi ý dùng cho HoughCircles (trên ảnh ép):")
    print(f"   MIN_RAD = {min_rad}")
    print(f"   MAX_RAD = {max_rad}")
    print("👉 Gợi ý cho nhánh Contours:")
    print(f"   CIRC_MIN = {circ_min_suggest:.2f}   (tăng nếu nhiều nhiễu; giảm nếu bỏ sót)")
    print(f"   AREA_MIN ≈ {area_min_suggest} px²   (điểm khởi đầu; tinh chỉnh theo preview)")
    print("Preview lưu tại:", os.path.abspath(PREVIEW_OUT))
    print("====================================================")

if __name__ == "__main__":
    main()