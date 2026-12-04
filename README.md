
<p align="center">
  <img src="https://visitor-badge.laobi.icu/badge?page_id=TrieuHzang.baby-sleep-safety-monitor&left_text=Luot%20truy%20cap" alt="Lượt truy cập">
</p>

<h1 align="center">Hệ thống giám sát an toàn giấc ngủ và cảnh báo cho trẻ sơ sinh</h1>

<p align="center"><strong>Baby Sleep Safety Monitor - Raspberry Pi 4</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/N%E1%BB%81n%20t%E1%BA%A3ng-Raspberry%20Pi%204-C51A4A?logo=raspberrypi&logoColor=white" alt="Raspberry Pi 4">
  <img src="https://img.shields.io/badge/Ng%C3%B4n%20ng%E1%BB%AF-Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/H%E1%BB%87%20%C4%91i%E1%BB%81u%20h%C3%A0nh-Linux-FCC624?logo=linux&logoColor=black" alt="Linux">
  <img src="https://img.shields.io/badge/C%C3%B4ng%20ngh%E1%BB%87-Edge%20AI-007ACC" alt="Edge AI">
</p>

**Đồ án tốt nghiệp - Chuyên ngành Phát triển hệ thống nhúng, Học viện Kỹ thuật Mật mã.**

<p align="center">
  <img src="./docs/images/san_pham.jpg" width="850" alt="Nguyên mẫu hệ thống">
</p>
<p align="center"><i>Hình 1. Nguyên mẫu hệ thống giám sát an toàn giấc ngủ cho trẻ sơ sinh</i></p>

## 1. Giới thiệu

Đề tài xây dựng hệ thống giám sát giấc ngủ trẻ sơ sinh trên nền tảng **Raspberry Pi 4**, kết hợp xử lý hình ảnh, âm thanh và truyền thông để phát hiện các tình huống cần người chăm sóc chú ý. Các mô hình trí tuệ nhân tạo được thực thi trực tiếp trên thiết bị (Edge AI), không cần gửi dữ liệu đến máy chủ để suy luận.

Hệ thống tập trung vào ba nhóm tình huống: **tư thế nằm sấp**, **vùng mặt bị che phủ** và **tiếng khóc**. Khi nhận diện được sự kiện phù hợp với chính sách giám sát, hệ thống điều phối thông báo qua Telegram, sử dụng SMS làm kênh dự phòng, quản lý phát âm thanh trắng và lưu lịch sử sự kiện bằng SQLite.

Các chức năng chính:

- Phát hiện và xác nhận đối tượng trẻ trong khung hình.
- Nhận diện tư thế ngủ từ hình ảnh và các điểm đặc trưng cơ thể.
- Phân tích vùng đầu để xác định tình trạng che phủ mặt.
- Nhận diện tiếng khóc từ microphone.
- Xác nhận trạng thái theo thời gian, hạn chế cảnh báo do kết quả tức thời.
- Gửi cảnh báo qua Telegram, hỗ trợ xác nhận đã nhận thông báo và cảnh báo SMS dự phòng.
- Điều khiển âm thanh trắng theo điều kiện vận hành của hệ thống.
- Ghi nhận sự kiện và thông tin cảnh báo vào cơ sở dữ liệu SQLite.
- Giám sát trong điều kiện thiếu sáng nhờ camera NoIR và đèn hồng ngoại.

## 2. Thiết kế phần cứng

| STT | Thành phần | Vai trò | Kết nối |
| :---: | --- | --- | --- |
| 1 | Raspberry Pi 4 | Xử lý dữ liệu, chạy mô hình AI và điều phối hệ thống | Bộ xử lý trung tâm |
| 2 | Camera Raspberry Pi NoIR V2 | Thu nhận hình ảnh | CSI |
| 3 | Đèn hồng ngoại 850 nm, 5 V – 3 W | Chiếu sáng hỗ trợ camera khi thiếu sáng | Nguồn cấp riêng |
| 4 | Microphone USB | Thu nhận âm thanh | USB |
| 5 | Loa USB | Phát âm thanh trắng | USB |
| 6 | SIM7600CE 4G HAT | Gửi cảnh báo SMS dự phòng | USB |
| 7 | Giá đỡ và bộ nguồn | Cố định, cấp nguồn cho các thành phần | Theo từng thiết bị |

**Raspberry Pi 4** thực hiện thu nhận dữ liệu từ camera và microphone, tiền xử lý, suy luận mô hình, xác nhận trạng thái và điều phối cảnh báo.

**Camera NoIR V2** sử dụng cảm biến Sony IMX219 (8 MP), kết nối qua CSI. Do không có bộ lọc chặn tia hồng ngoại, camera có thể kết hợp với đèn hồng ngoại 850 nm để thu ảnh trong điều kiện thiếu sáng. Đèn hồng ngoại sử dụng **nguồn cấp riêng**, không lấy nguồn từ GPIO.

**Microphone và loa** kết nối qua USB. Hệ thống sử dụng ALSA để làm việc với thiết bị âm thanh trên Raspberry Pi.

**SIM7600CE** kết nối với Raspberry Pi bằng **USB**, đồng thời nhận dữ liệu và nguồn qua cổng USB này. Chương trình giao tiếp với module qua cổng nối tiếp USB và các lệnh AT; không dùng GPIO để truyền dữ liệu với SIM7600CE trong cấu hình triển khai.

## 3. Kiến trúc phần mềm

### 3.1. Công nghệ sử dụng

| Thành phần | Công nghệ |
| --- | --- |
| Hệ điều hành | Raspberry Pi OS / Linux |
| Ngôn ngữ lập trình | Python |
| Phát hiện đối tượng | YOLO |
| Ước lượng tư thế | RTMPose-m |
| Nhận diện tiếng khóc | Mô hình âm thanh dựa trên YAMNet |
| Thực thi mô hình | ONNX Runtime, TensorFlow Lite |
| Xử lý hình ảnh | OpenCV |
| Thu và phát âm thanh | ALSA |
| Gửi thông báo | Telegram Bot API |
| Gửi SMS | SIM7600CE, lệnh AT |
| Lưu trữ sự kiện | SQLite |
| Quản lý mã nguồn | Git, GitHub |

### 3.2. Nguyên lý hoạt động

Hệ thống có hai nhánh xử lý chính:

- **Nhánh hình ảnh:** Camera -> phát hiện trẻ -> xác nhận đối tượng -> trích xuất vùng ảnh -> ước lượng các điểm đặc trưng -> phân tích tư thế và tình trạng che phủ mặt.
- **Nhánh âm thanh:** Microphone -> tiền xử lý tín hiệu -> suy luận mô hình nhận diện tiếng khóc -> xác nhận theo thời gian.

Kết quả từ hai nhánh được đưa đến bộ điều phối sự kiện. Thành phần này quyết định việc gửi thông báo, xử lý xác nhận, kích hoạt SMS dự phòng, điều khiển âm thanh trắng và ghi nhận sự kiện.

<p align="center">
  <img src="./docs/images/luudo_tongquat.jpg" width="450" alt="Lưu đồ hoạt động tổng quát">
</p>
<p align="center"><i>Hình 2. Lưu đồ hoạt động tổng quát của hệ thống</i></p>

## 4. Các chức năng chính

### 4.1. Phát hiện và xác nhận trẻ

Mô hình **YOLO** phát hiện trẻ trong khung hình và trả về khung giới hạn (Bounding Box) cùng độ tin cậy. Hệ thống áp dụng cơ chế **Baby Gate** để xác nhận đối tượng cần giám sát trước khi chuyển sang các bước xử lý tiếp theo.

Từ khung giới hạn đã phát hiện, chương trình trích xuất **vùng quan tâm (ROI)** chứa trẻ để làm đầu vào cho mô hình phân tích tư thế. Đây là thao tác cắt vùng ảnh phục vụ xử lý, không phải phát hiện trẻ lần thứ hai.

Khi không đủ điều kiện xác nhận, hệ thống áp dụng **chính sách trạng thái không xác định (Unknown Policy)** thay vì tự động kết luận trạng thái an toàn.

<p align="center">
  <img src="./docs/images/baby_detect.jpg" width="550" alt="Kết quả phát hiện trẻ">
</p>
<p align="center"><i>Hình 3. Kết quả phát hiện trẻ bằng YOLO</i></p>

### 4.2. Ước lượng điểm đặc trưng và nhận diện tư thế

Mô hình **RTMPose-m** trích xuất các điểm đặc trưng trên cơ thể trẻ từ vùng ảnh đã cắt. Các đặc trưng này được sử dụng để hỗ trợ phân tích tư thế ngủ.

<p align="center">
  <img src="./docs/images/rtmpose_results.jpg" width="800" alt="Kết quả ước lượng điểm đặc trưng">
</p>
<p align="center"><i>Hình 4. Kết quả ước lượng các điểm đặc trưng cơ thể</i></p>

Các trạng thái tư thế được biểu diễn như sau:

| Trạng thái | Ý nghĩa |
| --- | --- |
| `SAFE` | Tư thế không nằm sấp thuộc phạm vi nhận diện của mô hình. |
| `PRONE` | Tư thế nằm sấp. |
| `UNKNOWN` | Chưa đủ thông tin để kết luận. |

Hệ thống sử dụng **chuỗi 5 khung hình** để hỗ trợ phân tích và xác nhận tư thế, giảm ảnh hưởng của nhiễu và chuyển động tức thời. Việc lựa chọn số khung hình nhằm cân bằng giữa độ ổn định, độ trễ và tài nguyên tính toán của Raspberry Pi 4.

> `SAFE` là nhãn phân loại tư thế, không đồng nghĩa trẻ chắc chắn an toàn về mặt y tế.

### 4.3. Nhận diện tình trạng che phủ vùng mặt

Chương trình xác định vùng quan tâm chứa đầu trẻ (**Head ROI**) rồi phân tích khả năng che phủ mặt. Việc tách riêng vùng đầu giúp hạn chế ảnh hưởng từ nền ảnh và các vùng cơ thể không liên quan.

<p align="center">
  <img src="./docs/images/roi_head.jpg" width="600" alt="Vùng quan tâm chứa đầu trẻ">
</p>
<p align="center"><i>Hình 5. Kết quả xác định vùng đầu</i></p>

<p align="center">
  <img src="./docs/images/face_covered.jpg" width="600" alt="Kết quả phát hiện che mặt">
</p>
<p align="center"><i>Hình 6. Kết quả nhận diện tình trạng che phủ vùng mặt</i></p>

| Trạng thái | Ý nghĩa |
| --- | --- |
| `CLEAR` | Không phát hiện tình trạng che phủ vùng mặt. |
| `COVERED` | Phát hiện dấu hiệu vùng mặt bị che phủ. |
| `UNKNOWN` | Chưa đủ thông tin để kết luận. |

Chức năng dựa trên dữ liệu hình ảnh, **không trực tiếp đo nhịp thở hay chỉ số sinh tồn**.

### 4.4. Nhận diện tiếng khóc

Âm thanh từ microphone được thu ở cấu hình **16 kHz, một kênh, PCM 16 bit**, sau đó được tiền xử lý và đưa vào mô hình TensorFlow Lite dựa trên YAMNet.

Quá trình xử lý gồm thu nhận âm thanh, chuẩn hóa dữ liệu, suy luận mô hình, đánh giá độ tin cậy và xác nhận kết quả theo thời gian. Trạng thái được biểu diễn là `CRY` (có tiếng khóc) hoặc `NO CRY` (không có tiếng khóc).

Việc xác nhận theo nhiều cửa sổ âm thanh giúp hạn chế kích hoạt do nhiễu hoặc tín hiệu ngắn. Các ngưỡng nhận diện và chính sách xác nhận được quản lý trong mã nguồn tương ứng với từng phiên bản thử nghiệm.

### 4.5. Xác nhận trạng thái theo thời gian

Kết quả suy luận đơn lẻ có thể sai lệch do thay đổi ánh sáng, chuyển động, che khuất hoặc tiếng ồn. Vì vậy, hệ thống kết hợp các kết quả theo thời gian trước khi xác nhận sự kiện cần xử lý, đồng thời có cơ chế hạn chế cảnh báo lặp lại liên tục.

### 4.6. Cảnh báo qua Telegram và SMS

**Telegram** là kênh cảnh báo chính. Thông báo có thể kèm loại sự kiện, thời điểm xảy ra và ảnh chụp đối với các sự kiện hình ảnh. Hệ thống hỗ trợ **xác nhận đã nhận cảnh báo (ACK)** để quản lý trạng thái xử lý.

**SMS qua SIM7600CE** là kênh cảnh báo dự phòng, được điều phối theo điều kiện cảnh báo và trạng thái của kênh chính. Thông tin gửi và phản hồi của module được xử lý bằng các lệnh AT.

<p align="center">
  <img src="./docs/images/telegram_alert.jpg" width="750" alt="Cảnh báo qua Telegram">
</p>
<p align="center"><i>Hình 7. Thông báo và xác nhận cảnh báo qua Telegram</i></p>

<p align="center">
  <img src="./docs/images/sms_alert.jpg" width="650" alt="Cảnh báo SMS dự phòng">
</p>
<p align="center"><i>Hình 8. Tin nhắn SMS cảnh báo dự phòng</i></p>

### 4.7. Phát âm thanh trắng

Hệ thống hỗ trợ phát âm thanh trắng qua loa USB nhằm phục vụ chức năng hỗ trợ chăm sóc trẻ. Việc phát âm thanh được điều phối theo trạng thái giám sát và các điều kiện kích hoạt; **không phải cứ phát hiện tiếng khóc là loa sẽ phát ngay**.

### 4.8. Lưu trữ sự kiện

Cơ sở dữ liệu **SQLite** lưu thông tin sự kiện, trạng thái cảnh báo và các dữ liệu phục vụ theo dõi, kiểm thử. Đối với sự kiện hình ảnh phù hợp, hệ thống có thể lưu ảnh tại thời điểm phát hiện.

## 5. Lưu đồ thuật toán

### 5.1. Xử lý hình ảnh

<p align="center">
  <img src="./docs/images/luudo_hinhanh.jpg" width="750" alt="Lưu đồ xử lý hình ảnh">
</p>
<p align="center"><i>Hình 9. Lưu đồ xử lý hình ảnh</i></p>

### 5.2. Nhận diện tiếng khóc

<p align="center">
  <img src="./docs/images/luudo_tiengkhoc.jpg" width="450" alt="Lưu đồ nhận diện tiếng khóc">
</p>
<p align="center"><i>Hình 10. Lưu đồ nhận diện tiếng khóc</i></p>

### 5.3. Điều phối cảnh báo

<p align="center">
  <img src="./docs/images/luudo_canhbao.jpg" width="750" alt="Lưu đồ xử lý cảnh báo">
</p>
<p align="center"><i>Hình 11. Lưu đồ xử lý và điều phối cảnh báo</i></p>

## 6. Cấu trúc kho mã nguồn

```text
baby-sleep-safety-monitor/
├── configs/                         # Cấu hình dữ liệu và mô hình
├── datasets/
│   └── posture_v4/                  # Bộ dữ liệu tư thế được công bố
├── docs/
│   ├── images/                     # Ảnh hệ thống, kết quả và lưu đồ
│   ├── DATASETS_AND_MODELS.md
│   └── SOURCE_NOTES.md
├── models/                          # Các mô hình AI
├── src/
│   ├── step260r46i_candidate/       # Chương trình tích hợp Real Baby
│   ├── step260r46f_candidate/       # Các thành phần tích hợp liên quan
│   ├── real_baby_unified_v31/       # Xử lý thị giác và tư thế
│   ├── baby_monitor_runtime_v1/     # Các thành phần xử lý nền tảng
│   ├── yamnet_cry_pipeline_v2/     # Xử lý tiếng khóc và cảnh báo
│   └── research/                    # Mã nguồn nghiên cứu tư thế V2/V3
├── results/
│   ├── system_tests/               # Kiểm thử toàn hệ thống
│   ├── vision/                     # Kiểm thử thị giác và vùng đầu
│   └── research/                   # Kết quả nghiên cứu theo giai đoạn
├── .gitattributes
├── .gitignore
└── README.md
```

Sơ đồ chỉ thể hiện các thư mục chính; mã nguồn còn có những thư mục theo từng bước phát triển và thử nghiệm.

**Mã nguồn chương trình tích hợp:** [`src/step260r46i_candidate/run_live.py`](src/step260r46i_candidate/run_live.py).

**Các bước nghiên cứu tư thế:** [`src/research/posture_candidate_v2/`](src/research/posture_candidate_v2/) và [`src/research/posture_candidate_v3/`](src/research/posture_candidate_v3/), bao gồm chọn dữ liệu, tạo tập dữ liệu, huấn luyện, so sánh phương án và đánh giá.

## 7. Dữ liệu và mô hình

Tài liệu [DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md) mô tả các bộ dữ liệu và mô hình được sử dụng trong quá trình xây dựng hệ thống.

- [`datasets/posture_v4/`](datasets/posture_v4/): dữ liệu tư thế và các tệp mô tả liên quan được công bố.
- [`models/`](models/): các mô hình AI phục vụ nghiên cứu và triển khai.
- [`configs/`](configs/): cấu hình và tài liệu liên quan đến dữ liệu, mô hình.
- [`src/research/`](src/research/): các chương trình xử lý dữ liệu, huấn luyện và đánh giá.

Một số dữ liệu gốc, thông tin riêng tư và tài nguyên phụ thuộc môi trường triển khai không được đưa vào kho mã nguồn công khai.

## 8. Kiểm thử và kết quả thực nghiệm

Hệ thống được kiểm thử theo từng chức năng và ở mức tích hợp, bao gồm phát hiện trẻ, nhận diện tư thế, che phủ mặt, tiếng khóc, thu nhận dữ liệu trong điều kiện thiếu sáng, gửi cảnh báo, điều khiển âm thanh và ghi nhật ký sự kiện.

Các tiêu chí đánh giá mô hình gồm độ chính xác, độ chính xác dự đoán dương (Precision), độ bao phủ (Recall), điểm F1, ma trận nhầm lẫn và thời gian suy luận, tùy theo đặc điểm từng bài toán.

### 8.1. Kiểm thử hệ thống

| Tài liệu | Nội dung |
| --- | --- |
| [Ma trận kiểm thử](results/system_tests/FINAL_SYSTEM_TEST_MATRIX.csv) | Các trường hợp kiểm thử chức năng. |
| [Báo cáo kiểm thử](results/system_tests/FINAL_SYSTEM_TEST_REPORT.json) | Kết quả kiểm thử hệ thống. |
| [Danh mục bản triển khai](results/system_tests/FINAL_DEPLOYMENT_MANIFEST.json) | Thành phần và tài nguyên của bản triển khai được ghi nhận. |
| [Kiểm thử xử lý hình ảnh](results/vision/) | Kết quả kiểm thử nhận diện thị giác, che mặt và vùng đầu. |

### 8.2. Nghiên cứu và đánh giá mô hình

| Nội dung | Tệp kết quả |
| --- | --- |
| So sánh đặc trưng tư thế BODY8 và ALL17 | [summary.json](results/research/posture_candidate_v2/results/step245e_compare_body8_all17/summary.json) |
| Đánh giá toàn bộ chuỗi xử lý tư thế | [STEP250B_RESULT.json](results/research/posture_candidate_v3/evidence/step250b_full_pipeline/STEP250B_RESULT.json) |
| Thử nghiệm mô hình tư thế V3.1 | [STEP250C_RESULT.json](results/research/posture_candidate_v3/evidence/step250c_candidate_v3_1/STEP250C_RESULT.json) |
| Kiểm tra phần mềm xử lý hình ảnh trên Pi | [STEP257D_RESULT.json](results/research/real_baby_unified_v31/evidence/step257d/STEP257D_RESULT.json) |
| Đánh giá nhận diện tiếng khóc | [step42_unseen_live_eval_v1.csv](results/research/yamnet_cry_pipeline_v2/pi_results/unseen_live_eval_v1/step42_unseen_live_eval_v1.csv) |
| Toàn bộ kết quả nghiên cứu được công bố | [results/research/](results/research/) |

Các tệp trong `results/research/` được giữ theo tên nhánh và giai đoạn nghiên cứu để bảo toàn nguồn gốc. **Kết quả của những thử nghiệm trung gian không đồng nghĩa với kết quả cuối cùng của hệ thống**, vì dữ liệu, mô hình và điều kiện đánh giá có thể khác nhau.

## 9. Cài đặt và khởi chạy

### 9.1. Phần mềm cần thiết

- Raspberry Pi OS và Python 3.
- OpenCV, NumPy, ONNX Runtime, TensorFlow Lite Runtime.
- ALSA, PySerial và SQLite.
- Các mô hình, thiết bị ngoại vi và cấu hình phù hợp với phiên bản triển khai.

### 9.2. Kiểm tra thiết bị

```bash
lsusb
arecord -l
aplay -l
ls /dev/ttyUSB*
```

Thông tin cần cấu hình gồm đường dẫn mô hình, thiết bị camera và âm thanh, thông tin Telegram, số điện thoại nhận SMS và cổng nối tiếp của SIM7600CE. Không công khai mã truy cập Telegram hoặc thông tin cá nhân trong mã nguồn.

### 9.3. Khởi chạy hệ thống

Hệ thống trong quá trình thực nghiệm được **khởi chạy thủ công** trên Raspberry Pi. Lệnh sử dụng trên bản triển khai gốc:

```bash
cd /home/pi4/step260r46i_candidate
python3 -u run_live.py --real --speaker-real --volume-checked --seconds 0 --max-events 3 | python3 -u simple_real_log_1hz.py
```

Đây là lệnh sử dụng trong môi trường đã chuẩn bị đầy đủ thư viện, mô hình, đường dẫn và thiết bị; không phải lệnh bảo đảm chạy ngay sau khi tải kho mã nguồn về một thiết bị khác.

## 10. Kết quả đạt được và hạn chế

### 10.1. Kết quả đạt được

- Hoàn thiện nguyên mẫu giám sát trên Raspberry Pi 4.
- Tích hợp thu nhận hình ảnh, âm thanh và các thiết bị ngoại vi.
- Triển khai các mô hình AI trực tiếp trên thiết bị nhúng.
- Xây dựng cơ chế phát hiện trẻ, phân tích tư thế và che phủ mặt.
- Xây dựng chức năng nhận diện tiếng khóc và xác nhận theo thời gian.
- Tích hợp cảnh báo Telegram, xác nhận thông báo và SMS dự phòng.
- Tích hợp phát âm thanh trắng và ghi nhận sự kiện bằng SQLite.
- Thực hiện các thử nghiệm riêng lẻ và tích hợp trên hệ thống thực tế.

### 10.2. Hạn chế

- Kết quả nhận diện phụ thuộc vào góc camera, ánh sáng và mức độ che khuất.
- Bộ dữ liệu chưa bao phủ mọi tình huống có thể xuất hiện trong thực tế.
- Tài nguyên tính toán của Raspberry Pi 4 còn hạn chế.
- Chất lượng nhận diện tiếng khóc phụ thuộc vào tiếng ồn và vị trí microphone.
- Việc gửi cảnh báo chịu ảnh hưởng của trạng thái kết nối mạng và module truyền thông.
- Cần đánh giá thêm độ ổn định khi vận hành liên tục trong thời gian dài.

## 11. Hướng phát triển

- Mở rộng bộ dữ liệu huấn luyện và kiểm thử.
- Cải thiện độ chính xác và độ ổn định của mô hình AI.
- Tối ưu tốc độ xử lý và mức sử dụng tài nguyên trên Raspberry Pi.
- Nghiên cứu lượng tử hóa mô hình để giảm chi phí suy luận.
- Bổ sung cơ chế tự khởi động và tự phục hồi khi có lỗi.
- Cải tiến cách bố trí phần cứng, giao diện theo dõi và truy xuất lịch sử.
- Mở rộng đánh giá trong nhiều điều kiện giám sát và thời gian vận hành dài hơn.

## 12. Tài liệu tham khảo

- [Tài liệu Raspberry Pi](https://www.raspberrypi.com/documentation/)
- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose)
- [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
- [YAMNet](https://www.tensorflow.org/hub/tutorials/yamnet)
- [ONNX Runtime](https://onnxruntime.ai/)
- [TensorFlow Lite](https://www.tensorflow.org/lite)
- [OpenCV](https://docs.opencv.org/)
- [Telegram Bot API](https://core.telegram.org/bots/api)
- [SQLite](https://www.sqlite.org/docs.html)

## Contact & Support

**Trieu Ha Giang** - Embedded Systems Engineering Student

```text
Thank you for visiting this repository.
If you have any questions or feedback about the game design or firmware, feel free to reach out directly.
```
> **Note:** A pre-built `.bin` firmware file is available in the `hardware/bin` directory, allowing users to flash and play the game directly without rebuilding the source code.

**My contact:**

[![Email](https://img.shields.io/badge/Email-trieuhagiang1312%40gmail.com-EA4335?style=flat\&logo=gmail\&logoColor=white)](mailto:trieuhagiang1312@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-TrieuHzang-181717?style=flat\&logo=github\&logoColor=white)](https://github.com/TrieuHzang)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-haazangg-0A66C2?style=flat\&logo=linkedin\&logoColor=white)](https://www.linkedin.com/in/haazangg/)

> **Note:** This system is a research prototype developed as part of a graduation thesis. It is not a certified medical device and is not intended to replace direct caregiver supervision. Some datasets, deployment resources, and private configurations are not publicly available in this repository.
