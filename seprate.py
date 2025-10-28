#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Fix tên ảnh "-vis/_vis/-preview/_preview" để khớp nhãn YOLO
# và CHIA 70/20/10 CHỈ trên ảnh có nhãn hợp lệ.

import os, glob, shutil, random
from collections import defaultdict

# ==== CHỈNH 3 ĐƯỜNG DẪN NÀY ====
IMG_DIR = r"C:\\RunPython\\autolabel_yolo\\preview"       # ảnh: bubble-001-vis.jpg, ...
LBL_DIR = r"C:\\RunPython\\autolabel_yolo\\labels"        # nhãn: bubble-001.txt, ...
OUT     = r"C:\\RunPython\\Bubble_split"                  # nơi xuất dữ liệu đã fix & split
# ===============================

SUFFIXES = ("-vis", "_vis", "-preview", "_preview")
CLASS_NAMES = ["bubble"]  # nếu chỉ có 1 class "bubble"
IMG_EXTS = (".jpg", ".jpeg", ".png")

random.seed(42)  # deterministic split

def strip_suffix(name: str) -> str:
    for s in SUFFIXES:
        if name.endswith(s):
            return name[:-len(s)]
    return name

def ensure_dirs(root):
    for sp in ["train","val","test"]:
        os.makedirs(os.path.join(root, sp, "images"), exist_ok=True)
        os.makedirs(os.path.join(root, sp, "labels"), exist_ok=True)

def is_valid_yolo_line(line: str) -> bool:
    """
    Hợp lệ nếu: >=5 token, token[0] là int >=0, các token còn lại là float.
    (Không ép 0..1 gắt gao để tránh mất dữ liệu do auto-label ngoài biên nhẹ)
    """
    parts = line.strip().split()
    if len(parts) < 5:
        return False
    try:
        cls = int(float(parts[0]))  # cho phép '0.0' -> 0
        if cls < 0:
            return False
        # tối thiểu kiểm tra số học cho x y w h (và các cột dư nếu có)
        for t in parts[1:]:
            float(t)
        return True
    except ValueError:
        return False

def has_nonempty_valid_labels(txt_path: str) -> tuple[bool, dict]:
    """
    Trả về (is_valid_file, stats)
    - is_valid_file: True nếu có ít nhất 1 dòng hợp lệ YOLO.
    - stats: đếm dòng trắng, comment, lỗi định dạng...
    """
    stats = {"blank":0, "comment":0, "invalid":0, "valid":0}
    if not os.path.exists(txt_path):
        return (False, stats)
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        # thử lại với latin-1
        with open(txt_path, "r", encoding="latin-1") as f:
            lines = f.readlines()

    for raw in lines:
        line = raw.strip()
        if not line:
            stats["blank"] += 1
            continue
        if line.startswith("#"):
            stats["comment"] += 1
            continue
        if is_valid_yolo_line(line):
            stats["valid"] += 1
        else:
            stats["invalid"] += 1

    return (stats["valid"] > 0, stats)

def main():
    ensure_dirs(OUT)

    # Thu ảnh
    imgs = []
    for pat in ("*.jpg","*.jpeg","*.png"):
        imgs += glob.glob(os.path.join(IMG_DIR, pat))
    imgs = sorted(imgs)

    pairs = []  # (img_path, lbl_path, base_clean, ext_lower)
    seen_base = set()

    # Counters để debug vì sao mất ảnh
    c_missing_lbl = 0
    c_dupe_after_strip = 0
    c_empty_or_invalid_lbl = 0
    lbl_invalid_detail = defaultdict(int)  # blank/comment/invalid/valid tổng hợp

    for img_path in imgs:
        base, ext = os.path.splitext(os.path.basename(img_path))
        ext_lower = ext.lower()
        if ext_lower not in IMG_EXTS:
            continue

        base_clean = strip_suffix(base)
        lbl_path = os.path.join(LBL_DIR, base_clean + ".txt")

        if not os.path.exists(lbl_path):
            c_missing_lbl += 1
            continue

        # tránh trùng sau khi bỏ hậu tố (giữ file đầu tiên)
        if base_clean in seen_base:
            c_dupe_after_strip += 1
            continue

        ok, stats = has_nonempty_valid_labels(lbl_path)
        if not ok:
            c_empty_or_invalid_lbl += 1
            # cộng dồn chi tiết
            for k,v in stats.items():
                lbl_invalid_detail[k] += v
            continue

        seen_base.add(base_clean)
        pairs.append((img_path, lbl_path, base_clean, ext_lower))

    n = len(pairs)
    if n == 0:
        print("❌ Không tìm thấy cặp ảnh-nhãn HỢP LỆ sau khi bỏ hậu tố và lọc label.")
        print("   Kiểm tra lại IMG_DIR, LBL_DIR, nội dung .txt và SUFFIXES.")
        return

    # Chia 70/20/10
    random.shuffle(pairs)
    n_train = int(0.7 * n)
    n_val   = int(0.2 * n)
    splits = (
        ("train", pairs[:n_train]),
        ("val",   pairs[n_train:n_train+n_val]),
        ("test",  pairs[n_train+n_val:]),
    )

    # Copy sang cấu trúc train/val/test
    counts = defaultdict(int)
    for split_name, items in splits:
        for img_path, lbl_path, base_clean, ext in items:
            out_img = os.path.join(OUT, split_name, "images", base_clean + ext)
            out_lbl = os.path.join(OUT, split_name, "labels", base_clean + ".txt")
            shutil.copy2(img_path, out_img)
            shutil.copy2(lbl_path, out_lbl)
            counts[split_name] += 1

    # classes.txt (hữu ích cho Roboflow/Ultralytics)
    with open(os.path.join(OUT, "classes.txt"), "w", encoding="utf-8") as f:
        for name in CLASS_NAMES:
            f.write(name + "\n")

    # Báo cáo
    print("✅ Hoàn tất. CHỈ lấy ảnh có nhãn HỢP LỆ.")
    print(f"  Tổng ảnh đủ điều kiện: {n}")
    print(f"    - train: {counts['train']}")
    print(f"    - val  : {counts['val']}")
    print(f"    - test : {counts['test']}")
    print()
    print("ℹ️  Ảnh bị loại:")
    print(f"    - Không tìm thấy file nhãn khớp        : {c_missing_lbl}")
    print(f"    - Trùng tên sau khi bỏ hậu tố (bỏ bớt) : {c_dupe_after_strip}")
    print(f"    - Nhãn rỗng / sai định dạng            : {c_empty_or_invalid_lbl}")
    if c_empty_or_invalid_lbl > 0:
        print("      Chi tiết nhãn lỗi (tổng số dòng):")
        for k in ["blank","comment","invalid","valid"]:
            print(f"        {k:8s}: {lbl_invalid_detail[k]}")
    print()
    print(f"📁 Thư mục xuất: {OUT}")
    print("→ Zip cả thư mục và Upload lên Roboflow (format YOLO).")
    print("  Roboflow sẽ nhận đúng train/val/test; nếu class khác 0, Roboflow sẽ tự tạo class mới.")

if __name__ == "__main__":
    main()
