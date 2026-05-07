# Pipeline chi tiết

## Bài toán

Phân loại ảnh mống mắt thành:

- `1`: real/live/bona fide
- `0`: fake/attack/spoof

Trong LivDet-Iris 2017 Clarkson:

- `Live_Final`, `LiveTesting` → real/live
- `Print`, `PrintTest` → fake/print attack
- `Patterrned_Final`, `PatternTesting` → fake/patterned contact lens

## Vì sao không random split toàn bộ?

Dataset đã có training và testing riêng. Cách đúng:

- Lấy `Clarkson Training` để tạo `train` và `val`.
- Giữ nguyên `ClarksonTesting` làm `test` cuối.

Nếu random toàn bộ ảnh, thông tin từ test có thể rò rỉ vào train, làm kết quả ảo.

## Metric quan trọng

- APCER = fake bị đoán là real / tổng fake
- BPCER = real bị đoán là fake / tổng real
- ACER = (APCER + BPCER) / 2

Trong hệ thống bảo mật, lỗi nguy hiểm nhất là **false accept**:

```text
ảnh fake nhưng model dự đoán real
```

## Thứ tự chạy

```bash
python src/prepare_metadata.py
python src/check_dataset.py
python src/split_train_val.py
python src/train.py --model efficientnet_b0 --pretrained
python src/evaluate.py
python src/visualize_errors.py
```
