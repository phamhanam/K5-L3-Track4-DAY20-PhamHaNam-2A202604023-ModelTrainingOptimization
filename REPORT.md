# Phạm Hà Nam · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán & Dữ liệu:** Phát hiện đối tượng (Object Detection) đồ bảo hộ lao động tại công trường sử dụng model **`yolo26n.pt`** trên bộ dữ liệu **Construction-PPE** (nguồn Ultralytics, AGPL-3.0, 12 lớp: `helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `forklift`, `no_vest`).
- **Chia tập không rò rỉ:** Bộ gốc 1,000 ảnh được chuẩn hóa qua `tools/prepare_data.py` thành **600 ảnh `train` / 200 ảnh `val` / 200 ảnh `test`** (SHA-256 `train`: `dea746f1...`, `val`: `c028b98e...`, `test`: `ff463f16...`), giữ tách biệt hoàn toàn 3 tập trước khi huấn luyện.
- **Metric & Người dùng mục tiêu:** Metric chính là **`mAP50-95`** và metric phụ là **`Recall`**. Người dùng mục tiêu là **kỹ sư / cán bộ an toàn lao động (HSE) tại công trường**; với họ, **lỗi bỏ sót (False Negative — bỏ qua người không đội mũ/không đeo kính) đắt hơn lỗi báo nhầm (False Positive)** vì ảnh hưởng trực tiếp tới an toàn tính mạng.

## 2. Baseline

- **Cấu hình (`base_s0`):** Model `yolo26n.pt`, `epochs=30`, `imgsz=640`, `batch=16`, `seed=0`, `optimizer=AdamW`, `lr0=0.002` (LR thực tế truyền đúng `0.002` từ `AdamW` thay vì bị `optimizer=auto` ghi đè; đỉnh `lr/pg0 ≈ 0.00185` ở epoch 3 sau warmup), chạy trên **Tesla T4** mất **7.52 phút**.
- **Kết quả trên tập `val` (200 ảnh, 12 lớp):** `mAP50-95 = 0.5167`, `mAP50 = 0.7395`, `Precision = 0.8540`, `Recall = 0.6765` (F1 đỉnh `0.7554` tại ngưỡng `0.3504`).
- **Lệnh chạy lại:**
  ```bash
  python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002
  python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
  ```

## 3. Chẩn đoán

![Đường cong huấn luyện base_s0](runs/base_s0/n20_curves.png)

- **Đọc đường cong:** `train box loss` giảm đều từ `~1.70` xuống `~1.17` và `val box loss` giảm song song từ `~1.85` xuống `~1.10` ở epoch 30 $\rightarrow$ **không bị overfitting**. Tuy nhiên, đường cong `lr/pg0` đạt đỉnh `~0.00185` ở epoch 3 rồi **giảm tuyến tính ngay lập tức về gần `0` (`~0.00008`) ở epoch 30**, khiến `val mAP50-95` đi ngang sớm quanh `0.517` ở 3 epoch cuối dù cả train và val loss vẫn đang giảm (hội tụ chưa tối ưu ở nửa sau).
- **Đọc Confusion Matrix & Ảnh lỗi trên `val` (`runs/_val/base_s0_val/`):** Trong khi các lớp có PPE (`goggles` 0.97, `Person` 0.97, `forklift` 0.94, `vest` 0.92) học rất tốt, **5 lớp vi phạm (`no_*`) bị sụp giảm nặng** — gây mất cân bằng `Precision = 0.8540` vs `Recall = 0.6765`:
  1. `no_goggle` chỉ đạt **0.44**, bị bỏ sót thành `background` tới **0.56** (ảnh cận cảnh `02a47f...` bắt được `no_helmet 0.9`, `no_vest 0.9`, `no_boots 0.9` nhưng miss hoàn toàn `no_goggle`; ảnh `...381.jpg` chỉ đạt conf `0.3`).
  2. Vật thể nhỏ/đứng xa trên giàn giáo (`source-8d0fe...`) và tháp điện gió (`source-c726...`) bị bỏ sót nhiều `no_gloves` (0.30 thành background), `no_boots` và `no_helmet` (0.21 thành background).
  3. Nhầm lẫn giữa có và không có đồ bảo hộ dưới điều kiện ánh sáng/áo tối màu (`no_boots` $\rightarrow$ `boots` 0.19, `no_vest` $\rightarrow$ `vest` 0.14 như ảnh `...127.jpg`, `no_helmet` $\rightarrow$ `helmet` 0.13).
- **3 Giả thuyết kiểm được (đổi đúng 1 biến trên `seed=0`):**
  1. **WSD (`--schedule wsd --decay 0.2`):** Giữ LR ổn định ở đỉnh trước khi decay ở 20% cuối sẽ giúp model có đủ biên độ cập nhật ở giai đoạn giữa để học các lớp khó (`no_*`), tăng `mAP50-95` và `Recall`.
  2. **HSV Brightness (`hsv_v=0.6`):** Tăng biến thiên độ sáng từ mặc định `0.4` lên `0.6` giúp model bất biến hơn trước bóng râm/ngược sáng, giảm nhầm lẫn `no_vest`/`vest` và `no_boots`/`boots`.
  3. **LP-FT (`--lpft 10 --freeze-layers 10`):** Đóng băng 10 layer backbone trong 10 epoch đầu để head ổn định trước khi fine-tune toàn mạng có thể giúp bảo toàn bộ lọc chi tiết nhỏ pretrained (`no_goggle`, `gloves`) hoặc ngược lại làm backbone thiếu lực thích nghi với lớp mới.

## 4. Thí nghiệm

Metric chính: **`mAP50-95`** | Metric phụ: **`Recall`** (trên `val` 200 ảnh).

| Run | Thay đổi so với baseline | Giả thuyết kiểm | `mAP50-95` trên val | `Recall` trên val | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| `base_s0` | — (Baseline, `seed=0`, `linear`) | — | 0.5167 | 0.6765 | 7.52 | Chuẩn đối chứng (`seed=0`) |
| `wsd_s0` | `--schedule wsd --decay 0.2` | GT1: Giữ LR đỉnh lâu hơn giúp học lớp khó | 0.5200 | 0.6798 | 8.07 | Tăng đều (+0.0033 mAP50-95, +0.0033 Recall, +0.0107 Precision) |
| `hsv_s0` | `hsv_v=0.6` | GT2: Đa dạng độ sáng giảm nhầm ánh sáng | 0.5128 | 0.6686 | 8.05 | Giảm (-0.0038 mAP50-95): biến thiên V mạnh làm mờ tương phản màu đồ bảo hộ vs áo thường |
| `lpft_s0` | `--lpft 10 --freeze-layers 10` (stage 2: 20 ep, `lr0=0.0002`) | GT3: Đóng băng backbone 10 epoch đầu | 0.4882 | 0.6212 | 7.82 | Giảm mạnh (-0.0285 mAP50-95): Precision tăng 0.9025 nhưng 20 epoch mở băng với LR giảm 10x không đủ để backbone học lớp mới (`no_*`), Recall tụt -0.0553 |
| `base_s1` | Baseline với `seed=1` | Đối chứng đa seed | 0.5146 | 0.6746 | 7.75 | Chuẩn đối chứng (`seed=1`) |
| `wsd_s1` | `--schedule wsd --decay 0.2`, `seed=1` | Kiểm độ ổn định của WSD | 0.5176 | 0.6871 | 8.13 | Tăng (+0.0030 mAP50-95, +0.0126 Recall, +0.0204 mAP50) |

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: wsd

- **So sánh ghép cặp theo seed (`seed=0`, `seed=1`) trên tập `val`:**
  - **Metric chính (`mAP50-95`):** `base = [0.51666, 0.51462]` vs `wsd = [0.51995, 0.51760]` $\rightarrow$ hiệu từng cặp: **`[+0.00330, +0.00297]`**, trung bình **`+0.00314`**, khoảng min–max **`[+0.00297, +0.00330]`** (không cắt 0), `p_signflip = 0.5`.
  - **Metric phụ (`Recall`):** `base = [0.67650, 0.67456]` vs `wsd = [0.67985, 0.68715]` $\rightarrow$ hiệu từng cặp: **`[+0.00335, +0.01258]`**, trung bình **`+0.00797`**, khoảng min–max **`[+0.00335, +0.01258]`** (không cắt 0), `p_signflip = 0.5`.
- **Đánh giá mức độ tin cậy:** WSD thắng Baseline trên **2/2 cặp seed** cho cả `mAP50-95` và `Recall` (không đánh đổi Recall lấy Precision; `mAP50` ở `s1` còn tăng `+0.0204`). Tuy nhiên, vì mới có **2 seed** (`p_signflip = 0.5`, chưa đủ cỡ mẫu để tính CI bootstrap 95%), kết quả mới cho thấy **xu hướng cải thiện nhất quán chứ chưa phải bằng chứng thống kê tuyệt đối**.

![So sánh val mAP50-95 giữa các cấu hình](runs/val_bars.png)

## 6. Ngưỡng

- **Quy tắc chọn trên `val` (`wsd_s0`):** Dùng `tools/calibrate.py runs/wsd_s0` theo quy tắc tối đa hóa **`F1`** trên tập `val` trước khi chạm vào `test`.
- **So sánh với mặc định `0.25`:**
  - Ngưỡng chọn **`0.4104`**: `Precision = 0.8955`, `Recall = 0.6672` (`F1 = 0.7647`).
  - Mặc định thư viện `0.2503`: `Precision = 0.7904`, `Recall = 0.7095` (`F1 = 0.7478`).
- **Khuyến nghị cho người dùng ở mục 1:** Ngưỡng `0.4104` giảm báo động giả rất tốt (`Precision` +10.5%) nhưng làm `Recall` giảm `~4.2%` so với `0.25`. Với cán bộ an toàn HSE coi trọng việc **không bỏ sót vi phạm PPE**, khi vận hành thực tế nên hạ ngưỡng xuống **`0.25–0.27`** (tại `0.2703` trên `val`, Recall đạt `0.7010`, Precision đạt `0.8077`) hoặc phân cấp cảnh báo ở vùng `0.25–0.41`.

![Đường cong Precision / Recall / F1 theo ngưỡng của wsd_s0](runs/wsd_s0/threshold.png)

## 7. Test (một lần)

- **Model & Ngưỡng chốt:** `runs/wsd_s0` với `threshold = 0.4104`.
- **Số lượt đo test:** **`1 lần`** theo `runs/TEST_LOG.txt` (`2026-12-04 08:41:08  wsd_s0  threshold=0.4104`).
- **Kết quả trên tập `test` (200 ảnh, 12 lớp):** **`mAP50-95 = 0.5247`**, **`mAP50 = 0.7373`**, **`Precision = 0.8622`**, **`Recall = 0.6735`**.
- **So sánh `test` vs `val`:** `mAP50-95` trên `test` (`0.5247`) cao hơn nhẹ so với `val` (`0.5200`, chênh `+0.0047`), còn `mAP50` (`0.7373` vs `0.7418`) và `Recall` (`0.6735` vs `0.6798`) thấp hơn rất nhẹ (`~0.5%–0.6%`). Mức chênh nhỏ (`< 0.007`) cho thấy model tổng quát hóa ổn định, không bị overfit vào tập `val`.

## 8. Hạn chế và bước tiếp

- **Hạn chế:** (1) Mới chạy 2 seed (`s0`, `s1`), chưa đủ để tính CI bootstrap; (2) Chỉ train 30 epoch với 600 ảnh train nên các lớp vi phạm nhỏ như `no_goggle` vẫn có Recall thấp; (3) Tập `val` 200 ảnh dùng chung cho chẩn đoán và chọn mô hình qua 6 lần chạy; (4) Dữ liệu từ một nguồn công khai, chưa kiểm chứng theo camera/ca chụp tại công trường mục tiêu.
- **Nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn:** (1) Bổ sung 500 ảnh tập trung vào lớp yếu (`no_goggle`, `no_gloves`, người đứng xa) và chia split theo nhóm camera/buổi chụp; (2) Chạy đủ 5 seed (`s0..s4`) và thử `imgsz=960` hoặc model cỡ `s` để tính CI bootstrap 95% cho WSD; (3) Hiệu chỉnh ngưỡng theo `--rule recall --target 0.75` phù hợp bài toán HSE.

## 9. Cách chạy lại

- **Môi trường:** Python `3.13.16`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.226`, GPU `Tesla T4`, notebook `notebooks/n20_colab.ipynb`.

```bash
pip install -r requirements.txt
python tools/prepare_data.py --source construction-ppe

python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
python tools/plots.py runs/base_s0

python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name hsv_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002 hsv_v=0.6
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/lpft_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name base_s1 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=1 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/base_s1 --data data/construction-ppe/data.yaml

python tools/train.py --name wsd_s1 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=1 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/wsd_s1 --data data/construction-ppe/data.yaml

python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall
python tools/plots.py runs/base_s0 runs/base_s1 runs/wsd_s0 runs/wsd_s1 --bars --out runs/val_bars.png

python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final --reuse
python verify.py
```
