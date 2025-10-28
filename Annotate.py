#!/usr/bin/env python3
import os, glob, cv2, numpy as np

# ======= CHỈNH THAM SỐ Ở ĐÂY =======
IMG_DIR  = r"C:\Users\Huyen\Desktop\runcode\Picture"          # ảnh đầu vào 640x640
OUT_DIR  = r"C:\Users\Huyen\Desktop\runcode\autolabel_yolo"   # nơi lưu labels + preview

# Hough (ưu tiên biên tròn) — siết chặt hơn để bớt nhiễu
MIN_RAD  = 6
MAX_RAD  = 25
DP       = 1.2
MIN_DIST = 10
PARAM1   = 100
PARAM2   = 24            # ↑ (tăng từ 22 -> 24 để giảm false)

# Fallback Contours
AREA_MIN = 350           # ↑ (300 -> 350) bỏ đốm nhỏ
CIRC_MIN = 0.45          # giữ 0.45 để không bỏ sót bóng hơi méo

CONF     = 0.9           # confidence giả định khi ghi nhãn (không bắt buộc với YOLO)
NMS_IOU  = 0.30          # Non-Max Suppression IoU
PAD      = 3             # ↑ nới bbox 3px quanh vòng tròn đã ước lượng (bớt hụt mép)
# ===================================

os.makedirs(OUT_DIR, exist_ok=True)
LBL_DIR = os.path.join(OUT_DIR, "labels")
PREV_DIR= os.path.join(OUT_DIR, "preview")
os.makedirs(LBL_DIR, exist_ok=True)
os.makedirs(PREV_DIR, exist_ok=True)

def to_yolo_bbox(x1, y1, x2, y2, W, H):
    w = max(1, x2 - x1); h = max(1, y2 - y1)
    xc = x1 + w/2; yc = y1 + h/2
    return xc/W, yc/H, w/W, h/H

def enhance(img_bgr):
    """
    Tiền xử lý để giảm nhầm điểm sáng ở tâm:
    - CLAHE tăng tương phản
    - Median blur làm dịu highlight
    - Làm dịu vùng rất sáng (200..255) về mức trung bình
    """
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8)).apply(g)
    blur  = cv2.medianBlur(clahe, 5)

    bright = cv2.inRange(blur, 200, 255)
    if np.any(bright):
        blur[bright > 0] = int(np.median(blur))

    norm = cv2.normalize(blur, None, 0, 255, cv2.NORM_MINMAX)
    return norm

def hough_detect(blur, W, H):
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=DP, minDist=MIN_DIST,
        param1=PARAM1, param2=PARAM2, minRadius=MIN_RAD, maxRadius=MAX_RAD
    )
    boxes = []
    if circles is not None:
        circles = np.round(circles[0]).astype(int)
        for (x, y, r) in circles:
            if r < MIN_RAD or r > MAX_RAD:
                continue
            # Tạo bbox từ vòng tròn (ôm trọn), cộng PAD để tránh hụt
            x1 = max(0, x - r - PAD); y1 = max(0, y - r - PAD)
            x2 = min(W, x + r + PAD); y2 = min(H, y + r + PAD)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2, CONF])
    return boxes

def contour_detect(blur, W, H):
    # Otsu + mở để bớt hạt nhỏ
    thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((3,3), np.uint8), 1)

    cnts = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]

    boxes = []
    for c in cnts:
        A = cv2.contourArea(c)
        if A < AREA_MIN:
            continue
        P = cv2.arcLength(c, True)
        if P <= 0:
            continue
        circularity = 4*np.pi*A/(P*P)
        if circularity < CIRC_MIN:
            continue

        # Thay vì dùng boundingRect trực tiếp (dễ "vuông to"),
        # ước lượng vòng tròn bao nhỏ nhất rồi sinh bbox từ r (ôm gọn, đỡ quá to)
        (cx, cy), r = cv2.minEnclosingCircle(c)
        cx, cy, r = float(cx), float(cy), float(r)
        x1 = max(0, int(round(cx - r - PAD)))
        y1 = max(0, int(round(cy - r - PAD)))
        x2 = min(W, int(round(cx + r + PAD)))
        y2 = min(H, int(round(cy + r + PAD)))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2, CONF])
    return boxes, thr

def nms(boxes, iou_thresh=0.3):
    """boxes: [x1,y1,x2,y2,score]"""
    if not boxes: return []
    b = np.array(boxes, dtype=float)
    x1,y1,x2,y2,sc = b.T
    areas = (x2-x1+1)*(y2-y1+1)
    order = sc.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2-xx1+1)
        h = np.maximum(0, yy2-yy1+1)
        inter = w*h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thresh]
    return [boxes[i] for i in keep]

def process_one(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return 0
    H, W = img.shape[:2]
    blur = enhance(img)

    labels = []

    # 1) Hough trước (chuộng biên tròn, ít nhầm đốm sáng sau enhance)
    boxes = hough_detect(blur, W, H)

    # 2) Fallback Contours (bắt thêm bóng mờ/biên yếu) nếu còn ít kết quả
    if len(boxes) < 5:
        cboxes, _ = contour_detect(blur, W, H)
        boxes += cboxes

    # 3) NMS để bỏ khung chồng
    boxes = nms(boxes, NMS_IOU)

    # 4) Ghi YOLO txt
    base = os.path.splitext(os.path.basename(img_path))[0]
    txt_path = os.path.join(LBL_DIR, base + ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for (x1,y1,x2,y2,_) in boxes:
            xc, yc, ww, hh = to_yolo_bbox(x1, y1, x2, y2, W, H)
            labels.append((0, xc, yc, ww, hh))
            f.write(f"{0} {xc:.6f} {yc:.6f} {ww:.6f} {hh:.6f}\n")

    # 5) Ảnh preview: vẽ khung bong bóng như cũ (KHÔNG có "khung to" ngoài ảnh)
    vis = img.copy()
    for (_, xc, yc, w, h) in labels:
        x1 = int((xc - w/2) * W); y1 = int((yc - h/2) * H)
        x2 = int((xc + w/2) * W); y2 = int((yc + h/2) * H)
        cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 1)
    cv2.imwrite(os.path.join(PREV_DIR, base + "_vis.jpg"), vis)

    return len(labels)

def main():
    exts = (".jpg",".jpeg",".png")
    imgs = []
    for e in exts:
        imgs += glob.glob(os.path.join(IMG_DIR, f"*{e}"))
    imgs = sorted(imgs)
    total_boxes = 0
    for i, p in enumerate(imgs, 1):
        n = process_one(p)
        total_boxes += n
        if i % 50 == 0:
            print(f"...{i}/{len(imgs)} images, total boxes={total_boxes}")
    print(f"✅ Done. Images={len(imgs)}, Boxes={total_boxes}")
    print(f"Labels : {LBL_DIR}")
    print(f"Preview: {PREV_DIR}")

if __name__ == "__main__":
    main()
