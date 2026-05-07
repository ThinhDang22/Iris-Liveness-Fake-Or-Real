# Iris Liveness Detection / Iris Presentation Attack Detection

Dự án này dùng dataset **LivDet-Iris 2017 Clarkson** để huấn luyện mô hình phân loại ảnh mống mắt:

- `real/live/bona fide` → nhãn `1`
- `fake/attack/spoof` gồm `print attack` và `patterned contact lens` → nhãn `0`

> File code này **không chứa dataset gốc**. Bạn cần tự đặt dataset vào thư mục `data/raw/LivDet2017/`.

---

## 1. Cấu trúc dataset cần đặt

Đặt dữ liệu như sau:

```text
iris_liveness_project_v2/
└── data/
    └── raw/
        └── LivDet2017/
            ├── Clarkson Training/
            │   ├── Live_Final/
            │   ├── Print/
            │   └── Patterrned_Final/
            │
            └── LivDet-2017-ClarksonTesting/
                ├── LiveTesting/
                ├── PrintTest/
                └── PatternTesting/
```

Lưu ý: `Patterrned_Final` trong bộ của bạn đang viết thừa chữ `r`. Code đã dùng đúng tên này.

---

## 2. Cài đặt môi trường

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nếu PowerShell chặn script, dùng tạm:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Linux / Google Cloud

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Chạy pipeline đầy đủ

```bash
python src/prepare_metadata.py --data-root data/raw/LivDet2017 --out-dir data/metadata
python src/check_dataset.py --metadata data/metadata/metadata_all.csv --sample-images 200
python src/split_train_val.py --metadata data/metadata/metadata_all.csv --out-dir data/metadata --val-size 0.15
python src/train.py --model efficientnet_b0 --epochs 40 --batch-size 32 --lr 0.0001 --image-size 224 --pretrained
python src/evaluate.py --model-path models/best_model.pth --csv data/metadata/test.csv --out-dir outputs
python src/visualize_errors.py --pred outputs/predictions.csv --out-dir outputs/errors --max-images 32
```

Hoặc chạy nhanh:

### Windows

```powershell
.\scripts\run_pipeline_windows.ps1
```

### Linux

```bash
bash scripts/run_pipeline_linux.sh
```

---

## 4. Dự đoán một ảnh

```bash
python src/predict.py --image path/to/iris.JPG --model-path models/best_model.pth
```

---

## 5. Chạy demo giao diện upload ảnh

```bash
streamlit run app/demo.py
```

---

## 6. Output chính

Sau khi train/evaluate, project sẽ sinh ra:

```text
models/best_model.pth
models/last_model.pth
outputs/history.csv
outputs/metrics.json
outputs/predictions.csv
outputs/confusion_matrix.png
outputs/roc_curve.png
outputs/false_accepts.csv
outputs/false_rejects.csv
outputs/errors/false_accepts_montage.png
outputs/errors/false_rejects_montage.png
```

---

## 7. Ý nghĩa metric

- **Accuracy**: tỷ lệ dự đoán đúng tổng thể.
- **F1-score**: cân bằng giữa precision và recall.
- **ROC-AUC**: khả năng phân biệt real/fake theo score.
- **APCER**: tỷ lệ ảnh fake bị nhận nhầm là real. Đây là lỗi nguy hiểm nhất.
- **BPCER**: tỷ lệ ảnh real bị nhận nhầm là fake.
- **ACER**: trung bình của APCER và BPCER.

Trong project này:

```text
label = 1 → real/live
label = 0 → fake/attack
score càng cao → ảnh càng giống real/live
```

---

## 8. Mô hình hỗ trợ

Bạn có thể chọn:

```bash
--model simple_cnn
--model resnet18
--model mobilenet_v2
--model efficientnet_b0
```

Khuyến nghị:

```bash
python src/train.py --model efficientnet_b0 --epochs 40 --batch-size 32 --lr 0.0001 --pretrained
```

Nếu máy yếu, dùng:

```bash
python src/train.py --model mobilenet_v2 --epochs 30 --batch-size 16 --lr 0.0001 --pretrained
```

---

## 9. Gợi ý viết báo cáo

Bố cục báo cáo nên gồm:

1. Giới thiệu bài toán Iris Presentation Attack Detection.
2. Dataset LivDet-Iris 2017 Clarkson.
3. Tiền xử lý và tổ chức dữ liệu.
4. Mô hình CNN/Transfer Learning.
5. Huấn luyện và tham số.
6. Kết quả Accuracy, F1, ROC-AUC, APCER, BPCER, ACER.
7. Phân tích lỗi false accept và false reject.
8. Demo hệ thống.
9. Kết luận và hướng phát triển.
