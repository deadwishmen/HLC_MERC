# HLC-MERC cho Kaggle với 2 × T4

## Chạy ngay

Import `HLC_MERC_Kaggle_2xT4.ipynb` vào Kaggle, chọn **GPU T4 x2**, gắn dữ liệu đã trích xuất đặc trưng theo Mi-CGA và chọn **Run All**. Notebook có đủ mã nguồn. Các tệp Python trong gói này dành cho trường hợp muốn sửa hoặc chạy trực tiếp từ dòng lệnh.

Tệp mặc định là `IEMOCAP_features_raw_6way.pkl`. Nếu dùng `IEMOCAP_features_raw_4way.pkl`, hãy đặt `NUM_CLASSES = 4`. Chỉ mở pickle từ nguồn đáng tin cậy. Gói mã không chứa IEMOCAP, trọng số đã huấn luyện hoặc kết quả trên dữ liệu thật.

| Biến trong ô đầu | Mặc định | Khi cần thay đổi |
|---|---|---|
| ROOT | "auto" | Chỉ định thư mục chứa pickle nếu có nhiều bản trùng tên trong /kaggle/input |
| FEATURE_ROOT | None | Chỉ định thư mục cha của ba thư mục đặc trưng nếu chúng được gắn riêng |
| N_GPU | 2 | 1 để chạy một GPU, 0 để thử CPU |
| AMP | True | False để dùng FP32 khi kiểm tra độ ổn định |
| GLOBAL_BATCH | 8 | Tổng số hội thoại trên tất cả GPU. Thay đổi giá trị này sẽ đổi số bước và lịch cập nhật gain |
| VARIANT | "full" | Các lựa chọn khác gồm baseline, quality, learnability và no-fallback |
| REFRESH_CACHE | False | Bật một lần nếu đã ghi đè các tệp .npy mà không thay đổi đường dẫn trong cùng phiên |
| SMOKE_ONLY | False | Bật để thử ba epoch giả lập, không cần gắn dữ liệu |
| COMPARE_ONE_GPU | False | Bật để chạy thêm một lượt tương đương trên một GPU và so thời gian |
| SAFE_NCCL | False | Chỉ bật khi gặp lỗi kết nối NCCL/P2P giữa hai GPU |

Ba thư mục đặc trưng là `deberta-large-4-UTT`, `wav2vec-large-c-UTT` và `manet_UTT`. Hỗ trợ cả `features/`, `features/features/` và đường dẫn riêng. Mỗi lượt thoại có một tệp `<uid>.npy` hoặc một thư mục `<uid>/*.npy`. Nếu có nhiều tệp, bộ đọc lấy trung bình từng tệp trước khi tính trung bình giữa các tệp, theo mã gốc.

## Chạy bằng dòng lệnh

Dùng Python 3.10 trở lên, NumPy và PyTorch có CUDA/NCCL cho hai GPU. Notebook sử dụng thêm pandas và IPython. Trong thư mục đã giải nén, có thể chạy thử trước với hai GPU.

```bash
python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29513 train.py --device cuda --smoke --amp --epochs 3 --quality-epochs 2 --out smoke.json
```

Chạy IEMOCAP 6 lớp với cấu hình mặc định của notebook.

```bash
python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29513 train.py --device cuda --micga-root auto --num-classes 6 --variant full --epochs 30 --quality-epochs 10 --batch-size 8 --seed 42 --amp --out /kaggle/working/full42.json
```

Dùng `--feature-root /duong/dan/den/features` khi gắn dữ liệu riêng. Có thể thay `--micga-root auto` bằng `--data <file.json>` với định dạng train, val, test, num_classes của bản gốc. Tùy chọn `--packed` nhận NPZ do `micga_data.prepare_cache` tạo. Chỉ chọn một nguồn dữ liệu. Khi không truyền `--amp` chương trình dòng lệnh chạy FP32.

## Đọc kết quả

Dòng `[rank 0/2]` và `[rank 1/2]` ghi thiết bị của từng tiến trình. Trường `world_size` trong tệp cấu hình là 2 khi DDP đang chạy. Danh sách `peak_train_mib_per_gpu` ghi mức cấp phát bộ nhớ cao nhất của PyTorch trên mỗi GPU trước phần test.

Notebook lưu kết quả trong `/kaggle/working/HLC_MERC/` theo từng lần chạy và nén kết quả thành ZIP. Mỗi lần có một thư mục riêng. Với dòng lệnh, phần đầu tên tệp theo giá trị của `--out`.

| Tệp trong thư mục 2gpu | Nội dung |
|---|---|
| results.json | Acc, weighted F1, macro F1 ở thang 0–1 và NLL cho clean, soft, hard, all |
| results.json.pt | state_dict của checkpoint có weighted F1 tốt nhất trên validation, giữ khóa tham số cũ |
| results.json.history.csv | Loss trung bình theo lượt thoại cả epoch, validation, gain, thời gian và số lượt thoại mỗi giây |
| results.json.run.json | Cấu hình, số lượng mẫu, epoch tốt nhất, mốc cập nhật gain và bộ nhớ GPU |
| test_metrics.csv | Điểm phân loại theo phần trăm, NLL giữ nguyên |
| timing.json và train.log | Thời gian khởi chạy đến khi kết thúc và log chi tiết |

Ba tệp cuối gồm test_metrics.csv, timing.json và train.log do notebook tạo. Nếu lấy lại checkpoint, khởi tạo theo `dims`, `hidden`, `num_classes` và `args.variant` trong tệp run.json. Hai cờ `use_quality` và `fallback` là cấu hình Python của biến thể.

```python
import json
from pathlib import Path
import torch
from hlc_model import Model, compact_grus

out = Path("results.json")  # Đổi theo thư mục chạy
meta = json.loads(Path(str(out) + ".run.json").read_text())
state = torch.load(str(out) + ".pt", map_location="cpu", weights_only=True)
model = Model(meta["dims"], meta["hidden"], meta["num_classes"], state["prior"])
model.load_state_dict(state)
variant = meta["args"]["variant"]
model.use_quality = variant not in ("baseline", "learnability")
model.fallback = variant not in ("baseline", "learnability", "no-fallback")
model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
compact_grus(model)
```

## Kiến trúc Hậu-Backbone QS-PCFH và Giao thức Huấn luyện

- **Giữ nguyên đặc trưng Mi-CGA và backbone hội thoại 3 nhánh GRU (`Branch.encode`)**, nâng cấp toàn bộ **các lớp sau backbone** theo kiến trúc **QS-PCFH** (*Quality-Shielded Predictive-Coding & Counterfactual Homeostatic Network*):
  1. **`PC-Adapter` (Mã hóa dự đoán nhân quả đa thang đo)**: Theo dõi đồng thời xu hướng cảm xúc chậm đa hằng số rã (4 thang EMA nhân quả vector hóa), sai số dự đoán từ trên xuống (affective surprisal) và độ lệch chuyển lượt tức thời trước khi qua lớp thích nghi phi tuyến `LayerNorm + GELU + Adapter`.
  2. **`QS-OrthoBridge` (Cầu nối chéo trực giao có khiên chắn chất lượng kép)**: Chiếu thông điệp cứu viện từ nhánh bạn lên không gian bù trực giao của nhánh đích và chắn bởi cổng chất lượng kép $q_j(1 - 0.5 q_i)$, giúp khử nhập nhằng cảm xúc giữa 3 nhánh mà không gây lây nhiễm nhiễu hay ký sinh vào nhánh Văn bản.
  3. **`CS-HomeoFuse` (Đồng thuận không gian con, Hợp lực song tuyến cặp nhánh & Sàn đạo hàm STE)**: Đồng hướng hóa `branch.head` với đầu ra hợp nhất, kết hợp tương tác Hadamard bậc hai có cổng trung bình điều hòa chất lượng và sàn đạo hàm cân bằng nội môi qua Straight-Through Estimator để ngăn nhánh mạnh bóp nghẹt đạo hàm của Âm thanh và Hình ảnh. Cổng neo năng lượng $\pi_{i,t}$ đảm bảo khi mất toàn bộ tín hiệu (`all`), mô hình tự động lùi chính xác về `prior`.
  4. **`SF-Controller` & Gây nhiễu bất đối xứng**: Đo lợi ích biên kết hợp thăm dò phản thực tế khi làm suy giảm nhánh bạn, chuẩn hóa `gain` tương đối không phụ thuộc hằng số cứng và bổ sung chế độ gây nhiễu bất đối xứng từng nhánh khi huấn luyện.
- Giữ hidden size 128 trên dữ liệu thật, AdamW với learning rate 0.003, gradient clipping 5, 30 epoch chính và 10 epoch cho phần chất lượng. Cách chia tập Mi-CGA giữ test gốc và tách 15% hội thoại train làm validation bằng seed 42. Việc chia theo hội thoại không bảo đảm độc lập người nói. Mô hình không sử dụng thông tin người nói làm đầu vào.
- Tạo các mô hình tham chiếu với vùng nhớ riêng, nạp trọng số rồi gọi `flatten_parameters()` cho từng GRU. Hai tiến trình chia ba fold tham chiếu theo tỷ lệ 2 và 1. GPU 0 tạo mục tiêu đánh giá chất lượng ngoài fold, học phần dự đoán chất lượng và đồng bộ trọng số đã đóng băng.
- Dữ liệu được đưa lên GPU một lần. Mỗi lần forward ghép mẫu sạch với mẫu nhiễu theo chiều batch. Gradient DDP được chuẩn hóa theo tổng số lượt thoại hợp lệ. Khi batch cuối chỉ có một hội thoại, tiến trình trống dùng hệ số loss bằng 0 để vẫn tham gia đồng bộ.
- Phần cập nhật thử trên adapter dùng lại đầu ra GRU và tính bằng FP32. Tiến trình 0 chia sẻ gain sau mỗi lần cập nhật. Lịch bắt đầu từ epoch 5 và xét mỗi 100 bước toàn cục khi dùng dữ liệu thật. Với 13 bước mỗi epoch, các lần cập nhật ở epoch 7, 15, 23 nếu đếm từ 0.
- Đánh giá trên GPU 0 bằng FP32 và đặt lại seed 2027 cho từng điều kiện test. Mỗi tiến trình có luồng nhiễu ngẫu nhiên riêng khi huấn luyện. AMP và cách chia batch có thể làm điểm khác với một GPU. Dòng loss trong mã cũ chỉ là batch cuối.
- Thử nghiệm soft, hard và all được áp dụng lên đặc trưng đã trích xuất. Điều kiện all xóa cả ba đầu vào. Cơ chế dự phòng chỉ tiến gần phân phối tiên nghiệm khi chất lượng dự đoán tiến về 0. Mô hình này sử dụng dữ liệu Mi-CGA và kiến trúc GRU của HLC-MERC trong tệp gốc.
- Thời gian xử lý dữ liệu ban đầu được đo riêng. Tỷ số thời gian một GPU chia cho thời gian hai GPU lớn hơn 1 cho thấy lợi ích của DDP ở lần đo đó. GRU nhỏ có thể bị giới hạn bởi chi phí đồng bộ.

## Kiểm tra tại chỗ

```bash
python test_logic.py
python test_loader.py
python test_shard.py
python test_qspcfh.py
python train.py --device cpu --smoke --epochs 3 --quality-epochs 2 --out smoke.json
```

Để kiểm tra đường dẫn thật mà không cần IEMOCAP, có thể tạo dữ liệu giả lập sáu lớp trong một thư mục trống.

```bash
python make_fixture.py demo_6way
python train.py --device cpu --micga-root demo_6way --epochs 2 --quality-epochs 1 --out fixture.json
```

Các kiểm thử dùng dữ liệu giả lập. Đã kiểm tra hai rank DDP bằng backend thử nghiệm chạy hai luồng CPU của PyTorch. Môi trường kiểm tra không có GPU NVIDIA và không hỗ trợ khởi tạo Gloo qua giao diện mạng. Chưa đo tốc độ trên T4, kiểm tra trực tiếp cuDNN/NCCL hoặc đánh giá IEMOCAP thật. Không dùng điểm giả lập làm kết quả nghiên cứu.
