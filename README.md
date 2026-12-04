<p align="center">
  <img src="https://visitor-badge.laobi.icu/badge?page_id=TrieuHzang.baby-sleep-safety-monitor&left_text=Repo%20Traffic" alt="Repo Traffic">
</p>

<h1 align="center">Baby Sleep Safety Monitor - Edge AI on Raspberry Pi 4</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Raspberry%20Pi%204-C51A4A?logo=raspberrypi&logoColor=white" alt="Platform">
  <img src="https://img.shields.io/badge/Language-Python-3776AB?logo=python&logoColor=white" alt="Language">
  <img src="https://img.shields.io/badge/OS-Embedded%20Linux-FCC624?logo=linux&logoColor=black" alt="OS">
  <img src="https://img.shields.io/badge/AI-Edge%20AI-007ACC" alt="AI">
</p>

**Đề tài: Thiết kế hệ thống giám sát an toàn giấc ngủ và cảnh báo cho trẻ sơ sinh**

Đồ án tốt nghiệp chuyên ngành Phát triển hệ thống nhúng — Học viện Kỹ thuật Mật mã.

<p align="center">
  <img src="./docs/images/san_pham.jpg" width="850" alt="Baby Sleep Safety Monitor">
</p>
<p align="center">
  <i>Hình 1. Nguyên mẫu hệ thống giám sát an toàn giấc ngủ cho trẻ sơ sinh</i>
</p>

## Documentation

| File | Nội dung |
| --- | --- |
| [README.md](README.md) | Tổng quan dự án, thiết kế phần cứng, phần mềm, các chức năng và nguyên lý hoạt động của hệ thống. |
| [docs/DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md) | Thông tin về bộ dữ liệu và các mô hình AI được sử dụng trong quá trình phát triển hệ thống. |

## Introduction

Baby Sleep Safety Monitor là hệ thống giám sát an toàn giấc ngủ cho trẻ sơ sinh được phát triển trên nền tảng Raspberry Pi 4, kết hợp công nghệ Edge AI, xử lý hình ảnh, xử lý âm thanh và truyền thông IoT.

Hệ thống có khả năng nhận diện các tình huống tiềm ẩn nguy cơ trong quá trình trẻ ngủ, bao gồm tư thế nằm sấp, tình trạng che phủ vùng mặt và sự xuất hiện của tiếng khóc. Kết quả nhận diện được xử lý trực tiếp trên thiết bị nhúng, sau đó được sử dụng để điều phối các chức năng cảnh báo và hỗ trợ người chăm sóc.

**Các đặc điểm nổi bật của hệ thống:**

- **On-device AI:** Thực hiện suy luận AI trực tiếp trên Raspberry Pi 4, không phụ thuộc vào máy chủ xử lý AI từ xa.
- **Multi-modal Processing:** Kết hợp hai nguồn dữ liệu hình ảnh và âm thanh trong quá trình giám sát.
- **Sleep Posture Recognition:** Nhận diện tư thế ngủ thông qua Computer Vision và các điểm đặc trưng cơ thể.
- **Face Coverage Detection:** Phát hiện tình trạng vùng mặt bị che phủ.
- **Cry Detection:** Nhận diện tiếng khóc bằng mô hình học sâu.
- **Night Monitoring:** Hỗ trợ giám sát trong điều kiện thiếu sáng bằng camera NoIR kết hợp nguồn chiếu sáng hồng ngoại.
- **Temporal Validation:** Xác nhận trạng thái theo thời gian nhằm hạn chế cảnh báo sai.
- **Remote Notification:** Gửi cảnh báo và tiếp nhận xác nhận từ người chăm sóc qua Telegram.
- **SMS Fallback:** Tích hợp kênh cảnh báo SMS dự phòng thông qua module SIM7600CE.
- **White Noise Control:** Điều khiển phát âm thanh hỗ trợ chăm sóc trẻ theo chính sách của hệ thống.
- **Event Logging:** Lưu trữ lịch sử sự kiện trực tiếp trên thiết bị bằng SQLite.

## I. Hardware

### Hardware Components

Hệ thống sử dụng Raspberry Pi 4 làm bộ xử lý trung tâm, kết hợp camera, microphone, loa, module truyền thông di động và nguồn chiếu sáng hồng ngoại.

| STT | Thành phần | Chức năng | Giao tiếp |
| :---: | --- | --- | :---: |
| 1 | Raspberry Pi 4 | Bộ xử lý trung tâm, thực hiện suy luận AI và điều phối hệ thống | - |
| 2 | Raspberry Pi Camera NoIR V2 | Thu nhận hình ảnh phục vụ giám sát | CSI |
| 3 | LED hồng ngoại 850 nm | Hỗ trợ quan sát trong điều kiện thiếu sáng | Nguồn độc lập |
| 4 | USB Microphone | Thu nhận dữ liệu âm thanh | USB |
| 5 | USB Speaker | Phát âm thanh White Noise | USB |
| 6 | SIM7600CE 4G HAT | Gửi tin nhắn SMS cảnh báo dự phòng | USB |
| 7 | Nguồn cấp và giá đỡ | Cấp nguồn và cố định các thành phần phần cứng | - |

### 1. Raspberry Pi 4

Raspberry Pi 4 đóng vai trò bộ xử lý trung tâm của toàn bộ hệ thống, đảm nhiệm các công việc:

- Thu nhận dữ liệu hình ảnh và âm thanh.
- Tiền xử lý dữ liệu đầu vào.
- Thực thi các mô hình AI.
- Phân tích và xác nhận trạng thái giám sát.
- Quản lý sự kiện và điều phối cảnh báo.
- Giao tiếp với các thiết bị ngoại vi.
- Lưu trữ thông tin sự kiện.

Việc sử dụng Raspberry Pi 4 cho phép triển khai các mô hình AI trực tiếp trên nền tảng Embedded Linux.

### 2. Raspberry Pi Camera NoIR V2

Camera NoIR V2 được sử dụng để thu nhận hình ảnh phục vụ các chức năng Computer Vision.

**Thông số và đặc điểm chính:**

- Cảm biến hình ảnh Sony IMX219.
- Độ phân giải cảm biến 8 MP.
- Giao tiếp CSI.
- Không tích hợp bộ lọc loại bỏ ánh sáng hồng ngoại.
- Hỗ trợ quan sát trong môi trường thiếu sáng khi kết hợp với nguồn chiếu sáng hồng ngoại.

Camera được bố trí tại vị trí phù hợp để quan sát khu vực giám sát của trẻ.

### 3. Infrared LED

Nguồn chiếu sáng hồng ngoại được sử dụng để hỗ trợ camera thu nhận hình ảnh trong điều kiện thiếu sáng.

| Thông số | Giá trị |
| --- | --- |
| Bước sóng | 850 nm |
| Điện áp | 5 V |
| Công suất danh định | 3 W |
| Phương thức cấp nguồn | Nguồn độc lập |

LED hồng ngoại được cấp nguồn riêng, không lấy nguồn trực tiếp từ các chân GPIO của Raspberry Pi.

### 4. USB Microphone

Microphone được sử dụng để thu nhận tín hiệu âm thanh từ môi trường giám sát.

Dữ liệu âm thanh được chuyển đến pipeline xử lý tín hiệu và mô hình học sâu nhằm phân biệt tiếng khóc với các âm thanh khác trong môi trường.

### 5. USB Speaker

Loa được sử dụng để phát âm thanh White Noise khi các điều kiện kích hoạt của hệ thống được đáp ứng.

Quá trình phát âm thanh được quản lý bởi System Runtime nhằm hạn chế việc kích hoạt không phù hợp.

### 6. SIM7600CE 4G HAT

Module SIM7600CE cung cấp kênh truyền thông qua mạng di động, phục vụ chức năng cảnh báo SMS dự phòng.

Raspberry Pi giao tiếp với module thông qua USB Serial và sử dụng tập lệnh AT để thực hiện:

- Kiểm tra trạng thái module.
- Kiểm tra trạng thái SIM.
- Kiểm tra trạng thái kết nối mạng di động.
- Thiết lập chế độ SMS.
- Gửi tin nhắn cảnh báo.
- Phân tích phản hồi từ module.

## II. Software Architecture

### Technologies and Frameworks

| Lĩnh vực | Công nghệ |
| --- | --- |
| Operating System | Raspberry Pi OS / Embedded Linux |
| Programming Language | Python |
| Object Detection | YOLO |
| Pose Estimation | RTMPose-m |
| Audio Classification | YAMNet |
| AI Inference | ONNX Runtime, TensorFlow Lite |
| Image Processing | OpenCV |
| Audio Acquisition | ALSA |
| Cellular Communication | SIM7600CE, AT Commands |
| Remote Notification | Telegram Bot API |
| Hardware Interface | CSI, USB, USB Serial |
| Database | SQLite |
| Version Control | Git, GitHub |

### Software Modules

Phần mềm được tổ chức theo hướng module hóa, phân chia thành các thành phần chức năng nhằm thuận tiện cho quá trình phát triển, tích hợp, kiểm thử và bảo trì.

| Module | Mô tả |
| --- | --- |
| Camera Acquisition | Thu nhận dữ liệu hình ảnh từ camera. |
| Audio Acquisition | Thu nhận dữ liệu âm thanh từ microphone. |
| Baby Detection | Phát hiện đối tượng trẻ trong khung hình. |
| Baby Gate | Xác nhận đối tượng giám sát hợp lệ. |
| ROI Extraction | Trích xuất vùng ảnh phục vụ các mô hình AI. |
| Pose Estimation | Trích xuất các điểm đặc trưng trên cơ thể. |
| Posture Recognition | Phân tích và nhận diện tư thế ngủ. |
| Face Coverage Detection | Nhận diện tình trạng che phủ vùng mặt. |
| Cry Detection | Phân loại âm thanh và nhận diện tiếng khóc. |
| Temporal Validation | Xác nhận trạng thái dựa trên chuỗi quan sát. |
| Event Decision | Tổng hợp trạng thái và quyết định sự kiện. |
| Alert Management | Điều phối cảnh báo và quản lý xác nhận. |
| SMS Communication | Giao tiếp với SIM7600CE và gửi SMS. |
| Audio Playback | Điều khiển phát âm thanh White Noise. |
| Database Logging | Lưu trữ thông tin sự kiện bằng SQLite. |
| System Runtime | Điều phối hoạt động của các thành phần trong hệ thống. |

### Edge AI Deployment

Các mô hình AI được triển khai trực tiếp trên Raspberry Pi 4 thông qua ONNX Runtime và TensorFlow Lite.

Kiến trúc Edge AI cho phép:

- Xử lý dữ liệu ngay tại thiết bị.
- Giảm phụ thuộc vào kết nối Internet trong quá trình nhận diện.
- Hạn chế truyền dữ liệu hình ảnh và âm thanh ra bên ngoài.
- Giảm nhu cầu sử dụng máy chủ xử lý AI.
- Tận dụng tài nguyên tính toán trên nền tảng hệ thống nhúng.

## III. System Functions

Phần này mô tả các chức năng chính của hệ thống, từ quá trình thu nhận dữ liệu, suy luận AI đến xác nhận sự kiện và điều phối cảnh báo.

### 1. Baby Detection

Mô hình YOLO được sử dụng để phát hiện đối tượng trẻ trong khung hình do camera thu nhận.

Kết quả phát hiện bao gồm tọa độ Bounding Box, độ tin cậy và thông tin lớp đối tượng.

<p align="center">
  <img src="./docs/images/baby_detect.jpg" width="500" alt="YOLO Baby Detection">
</p>
<p align="center">
  <i>Hình 2. Kết quả phát hiện đối tượng trẻ bằng mô hình YOLO</i>
</p>

Hệ thống sử dụng cơ chế **Baby Gate** để xác nhận đối tượng giám sát hợp lệ trước khi thực hiện các bước phân tích tiếp theo.

Sau khi đối tượng được xác nhận, tọa độ Bounding Box được sử dụng để trích xuất vùng ảnh ROI (Region of Interest) chứa trẻ.

Việc trích xuất ROI giúp:

- Tập trung xử lý vào đối tượng cần giám sát.
- Hạn chế ảnh hưởng của nền và các vật thể xung quanh.
- Chuẩn bị dữ liệu đầu vào cho mô hình phân tích tư thế.

Khi không đủ thông tin để xác nhận đối tượng hoặc trạng thái giám sát, hệ thống áp dụng **Unknown Policy** thay vì mặc định kết luận trẻ đang ở trạng thái an toàn.

### 2. Pose Estimation

RTMPose-m được sử dụng để trích xuất các điểm đặc trưng (Keypoints) trên cơ thể trẻ từ vùng ảnh ROI.

Các Keypoints cung cấp thông tin về vị trí tương đối giữa các bộ phận cơ thể, hỗ trợ quá trình phân tích đặc điểm tư thế.

<p align="center">
  <img src="./docs/images/rtmpose_results.jpg" width="850" alt="RTMPose Keypoint Estimation">
</p>
<p align="center">
  <i>Hình 3. Kết quả trích xuất các điểm đặc trưng cơ thể bằng RTMPose-m</i>
</p>

Thông tin đặc trưng cơ thể được sử dụng trong quá trình nhận diện tư thế ngủ, giúp hệ thống khai thác thêm thông tin về cấu trúc cơ thể thay vì chỉ dựa trên hình ảnh tổng thể.

### 3. Sleep Posture Recognition

Chức năng nhận diện tư thế ngủ tập trung vào việc phân biệt tư thế nằm sấp với các tư thế không nằm sấp thuộc phạm vi nhận diện của mô hình.

| Trạng thái | Mô tả |
| :---: | --- |
| SAFE | Nhận diện được tư thế không nằm sấp thuộc các lớp mô hình hỗ trợ. |
| PRONE | Phát hiện tư thế nằm sấp. |
| UNKNOWN | Chưa đủ thông tin để xác định tư thế. |

Hệ thống sử dụng chuỗi 5 khung hình phục vụ quá trình phân tích và xác nhận tư thế nhằm hạn chế ảnh hưởng của nhiễu, sai số nhận diện và các chuyển động tức thời.

Việc sử dụng chuỗi khung hình hướng đến sự cân bằng giữa độ ổn định của kết quả nhận diện, độ trễ phát hiện và tài nguyên tính toán trên Raspberry Pi 4.

> Trạng thái SAFE chỉ thể hiện kết quả phân loại tư thế trong phạm vi của mô hình, không khẳng định trẻ hoàn toàn an toàn về mặt y tế.

### 4. Head ROI Extraction

Sau khi xác định được đối tượng cần giám sát, hệ thống tiếp tục xác định vùng ảnh chứa đầu của trẻ.

<p align="center">
  <img src="./docs/images/roi_head.jpg" width="600" alt="Head ROI Extraction">
</p>
<p align="center">
  <i>Hình 4. Kết quả xác định và trích xuất vùng Head ROI</i>
</p>

Head ROI được sử dụng làm dữ liệu phục vụ quá trình phân tích trạng thái che phủ vùng mặt.

Việc giới hạn vùng xử lý giúp mô hình tập trung vào khu vực cần quan sát, hạn chế ảnh hưởng của phần thân, nền ảnh và các vật thể không liên quan.

### 5. Face Coverage Detection

Chức năng Face Coverage Detection được xây dựng nhằm nhận diện tình trạng vùng mặt của trẻ có khả năng bị che phủ bởi chăn, gối hoặc các vật thể khác.

<p align="center">
  <img src="./docs/images/face_covered.jpg" width="600" alt="Face Coverage Detection">
</p>
<p align="center">
  <i>Hình 5. Kết quả nhận diện tình trạng che phủ vùng mặt</i>
</p>

| Trạng thái | Mô tả |
| :---: | --- |
| CLEAR | Không phát hiện tình trạng che phủ vùng mặt. |
| COVERED | Phát hiện tình trạng vùng mặt có khả năng bị che phủ. |
| UNKNOWN | Chưa đủ thông tin để xác định trạng thái. |

Kết quả nhận diện được xác nhận theo thời gian trước khi tạo sự kiện cảnh báo.

Chức năng này đánh giá trạng thái che phủ dựa trên dữ liệu hình ảnh, không trực tiếp đo nhịp thở hoặc các chỉ số sinh tồn.

### 6. Cry Detection

Dữ liệu âm thanh được thu nhận liên tục thông qua USB Microphone và đưa vào pipeline xử lý âm thanh.

Hệ thống sử dụng mô hình phân loại tiếng khóc dựa trên YAMNet, được triển khai dưới định dạng TensorFlow Lite trên Raspberry Pi 4.

**Audio Configuration**

| Thông số | Giá trị |
| --- | --- |
| Sample Rate | 16 kHz |
| Audio Channel | Mono |
| Sample Format | Signed 16-bit PCM |
| Audio Interface | ALSA |
| Deployment Format | TensorFlow Lite |

**Audio Processing Pipeline**

1. Thu nhận tín hiệu âm thanh.
2. Chuẩn hóa dữ liệu đầu vào.
3. Tiền xử lý và trích xuất đặc trưng âm thanh.
4. Thực hiện suy luận mô hình.
5. Đánh giá độ tin cậy.
6. Xác nhận trạng thái theo thời gian.
7. Cập nhật trạng thái tiếng khóc.

| Trạng thái | Mô tả |
| :---: | --- |
| CRY | Phát hiện tiếng khóc. |
| NO CRY | Không phát hiện tiếng khóc. |

### 7. Temporal Validation

Kết quả suy luận AI tại một thời điểm có thể bị ảnh hưởng bởi nhiễu, điều kiện chiếu sáng, chuyển động của đối tượng hoặc các sai số của mô hình.

Do đó, hệ thống áp dụng cơ chế xác nhận trạng thái theo thời gian nhằm:

- Tăng tính ổn định của kết quả nhận diện.
- Hạn chế cảnh báo sai do kết quả suy luận tức thời.
- Phân biệt trạng thái ổn định với thay đổi ngắn hạn.
- Hạn chế kích hoạt cảnh báo liên tục không cần thiết.

Các kết quả từ nhánh hình ảnh và nhánh âm thanh được tổng hợp tại thành phần quản lý trạng thái và quyết định sự kiện.

### 8. Telegram Alert

Telegram được sử dụng làm kênh cảnh báo từ xa chính của hệ thống.

Khi phát hiện sự kiện cần cảnh báo, hệ thống gửi thông báo đến người chăm sóc thông qua Telegram Bot API.

Nội dung thông báo có thể bao gồm:

- Loại sự kiện.
- Thời điểm phát hiện.
- Thông tin trạng thái giám sát.
- Hình ảnh tại thời điểm xảy ra sự kiện đối với các sự kiện hình ảnh phù hợp.

<p align="center">
  <img src="./docs/images/telegram_alert.jpg" width="750" alt="Telegram Alert">
</p>
<p align="center">
  <i>Hình 6. Kết quả gửi và xác nhận cảnh báo qua Telegram</i>
</p>

Hệ thống hỗ trợ cơ chế **Acknowledgement (ACK)**, cho phép người chăm sóc xác nhận sau khi tiếp nhận thông báo.

Thông tin xác nhận được sử dụng trong quá trình quản lý sự kiện và điều phối cảnh báo dự phòng.

### 9. SMS Fallback

Bên cạnh Telegram, hệ thống tích hợp module SIM7600CE để cung cấp kênh cảnh báo SMS thông qua mạng di động.

Khi các điều kiện cảnh báo dự phòng được đáp ứng, hệ thống thực hiện gửi tin nhắn đến số điện thoại đã được cấu hình.

<p align="center">
  <img src="./docs/images/sms_alert.jpg" width="650" alt="SMS Fallback">
</p>
<p align="center">
  <i>Hình 7. Kết quả gửi tin nhắn SMS cảnh báo dự phòng</i>
</p>

Cơ chế SMS Fallback cung cấp thêm một phương thức tiếp cận người chăm sóc khi kênh cảnh báo chính không đáp ứng yêu cầu.

Quá trình truyền nhận giữa Raspberry Pi và SIM7600CE được thực hiện thông qua USB Serial và tập lệnh AT.

### 10. White Noise Control

Hệ thống hỗ trợ phát âm thanh White Noise thông qua USB Speaker.

Chức năng này được điều phối bởi System Runtime dựa trên trạng thái giám sát và các điều kiện kích hoạt.

Việc phát hiện tiếng khóc không đồng nghĩa với việc White Noise luôn được kích hoạt. Hệ thống còn xem xét các trạng thái và điều kiện điều khiển liên quan nhằm hạn chế việc phát âm thanh không phù hợp.

### 11. Event Logging

SQLite được sử dụng để lưu trữ thông tin sự kiện trực tiếp trên Raspberry Pi.

Thông tin ghi nhận phục vụ các mục đích:

- Theo dõi lịch sử hoạt động của hệ thống.
- Truy xuất các sự kiện đã phát hiện.
- Theo dõi quá trình gửi và xác nhận cảnh báo.
- Hỗ trợ phân tích kết quả giám sát.
- Hỗ trợ quá trình kiểm thử và gỡ lỗi.

Hệ thống cũng hỗ trợ lưu hình ảnh tại thời điểm phát hiện các sự kiện hình ảnh phù hợp.

## IV. System Sequence Logic

Phần này trình bày nguyên lý hoạt động của hệ thống thông qua các lưu đồ tổng quát, xử lý hình ảnh, xử lý tiếng khóc và điều phối cảnh báo.

### 1. Overall System Flow

Khi chương trình được khởi chạy, hệ thống thực hiện khởi tạo các thiết bị ngoại vi, nạp mô hình AI, chuẩn bị các thành phần truyền thông và lưu trữ.

Sau khi hoàn tất quá trình khởi tạo, hệ thống chuyển sang trạng thái giám sát, thực hiện thu nhận và xử lý dữ liệu hình ảnh, âm thanh.

Kết quả nhận diện từ các mô hình AI được tổng hợp để xác định trạng thái giám sát và điều phối các chức năng tương ứng.

<p align="center">
  <img src="./docs/images/luudo_tongquat.jpg" width="400" alt="Overall System Flowchart">
</p>
<p align="center">
  <i>Hình 8. Lưu đồ thuật toán tổng quát của hệ thống</i>
</p>

### 2. Image Processing Flow

Nhánh xử lý hình ảnh thực hiện các chức năng phát hiện trẻ, xác nhận đối tượng giám sát, trích xuất ROI, phân tích tư thế ngủ và nhận diện tình trạng che phủ vùng mặt.

Các kết quả nhận diện được xác nhận trước khi sử dụng để cập nhật trạng thái giám sát và quyết định sự kiện.

<p align="center">
  <img src="./docs/images/luudo_hinhanh.jpg" width="750" alt="Image Processing Flowchart">
</p>
<p align="center">
  <i>Hình 9. Lưu đồ thuật toán xử lý hình ảnh</i>
</p>

### 3. Cry Detection Flow

Nhánh xử lý âm thanh thực hiện thu nhận tín hiệu từ microphone, tiền xử lý dữ liệu, suy luận mô hình nhận diện tiếng khóc và xác nhận trạng thái theo thời gian.

Kết quả nhận diện được chuyển đến thành phần điều phối hệ thống để thực hiện các hành động phù hợp.

<p align="center">
  <img src="./docs/images/luudo_tiengkhoc.jpg" width="400" alt="Cry Detection Flowchart">
</p>
<p align="center">
  <i>Hình 10. Lưu đồ thuật toán nhận diện tiếng khóc</i>
</p>

### 4. Alert Management Flow

Khi phát hiện sự kiện cần cảnh báo, hệ thống áp dụng chính sách điều phối cảnh báo, gửi thông báo qua Telegram và theo dõi trạng thái xác nhận.

Kênh SMS dự phòng được kích hoạt khi đáp ứng các điều kiện đã thiết lập trong hệ thống.

Thông tin liên quan đến sự kiện và quá trình cảnh báo được ghi nhận phục vụ theo dõi và truy xuất.

<p align="center">
  <img src="./docs/images/luudo_canhbao.jpg" width="750" alt="Alert Management Flowchart">
</p>
<p align="center">
  <i>Hình 11. Lưu đồ thuật toán xử lý và điều phối cảnh báo</i>
</p>

## V. Repository Structure

```text
baby-sleep-safety-monitor/
│
├── configs/
│   └── datasets/
│
├── datasets/
│   └── posture_v4/
│
├── docs/
│   ├── images/
│   └── DATASETS_AND_MODELS.md
│
├── models/
├── src/
├── .gitattributes
├── .gitignore
└── README.md
```

| Directory / File | Description |
| --- | --- |
| `configs/` | Các tệp cấu hình phục vụ phát triển và huấn luyện mô hình. |
| `datasets/` | Dữ liệu và tài nguyên liên quan đến bộ dữ liệu. |
| `docs/` | Tài liệu kỹ thuật của dự án. |
| `docs/images/` | Hình ảnh hệ thống, lưu đồ thuật toán và kết quả thực nghiệm. |
| `models/` | Các mô hình AI phục vụ phát triển và triển khai. |
| `src/` | Mã nguồn xử lý, phát triển và tích hợp hệ thống. |
| `.gitattributes` | Cấu hình thuộc tính tệp trong Git. |
| `.gitignore` | Danh sách các tệp và thư mục được loại trừ khỏi Git. |
| `README.md` | Tài liệu giới thiệu tổng quan dự án. |

## VI. Getting Started

### 1. Hardware Requirements

- Raspberry Pi 4.
- Raspberry Pi Camera NoIR V2.
- LED hồng ngoại 850 nm.
- USB Microphone.
- USB Speaker.
- SIM7600CE 4G HAT.
- Nguồn cấp tương ứng.

### 2. Software Requirements

- Raspberry Pi OS / Linux.
- Python 3.
- OpenCV.
- NumPy.
- ONNX Runtime.
- TensorFlow Lite Runtime.
- ALSA.
- PySerial.
- SQLite.
- Các mô hình AI tương ứng với phiên bản triển khai.

### 3. Clone Repository

```bash
git clone https://github.com/TrieuHzang/baby-sleep-safety-monitor.git
cd baby-sleep-safety-monitor
```

### 4. Hardware Setup

1. Cố định Raspberry Pi tại vị trí phù hợp.
2. Kết nối Camera NoIR V2 với cổng CSI.
3. Kết nối USB Microphone.
4. Kết nối USB Speaker.
5. Kết nối module SIM7600CE thông qua USB.
6. Cấp nguồn độc lập cho LED hồng ngoại.
7. Điều chỉnh góc quan sát của camera.
8. Kiểm tra vị trí thu nhận âm thanh.
9. Kiểm tra nguồn cấp và các kết nối phần cứng.

### 5. Peripheral Verification

Kiểm tra danh sách thiết bị USB:

```bash
lsusb
```

Kiểm tra thiết bị thu âm:

```bash
arecord -l
```

Kiểm tra thiết bị phát âm thanh:

```bash
aplay -l
```

Kiểm tra các cổng Serial của module SIM7600CE:

```bash
ls /dev/ttyUSB*
```

### 6. System Configuration

Thiết lập các thông tin tương ứng với môi trường triển khai:

- Đường dẫn các mô hình AI.
- Thiết bị thu nhận hình ảnh.
- Thiết bị thu và phát âm thanh.
- Telegram Bot Token.
- Telegram Chat ID.
- Số điện thoại nhận cảnh báo SMS.
- Cổng Serial của module SIM7600CE.
- Các tham số nhận diện và điều phối cảnh báo.

> Note: Không công khai Bot Token, Chat ID, số điện thoại hoặc các thông tin xác thực cá nhân trong mã nguồn.

### 7. System Startup

Hệ thống hiện được khởi động thủ công trên Raspberry Pi thông qua chương trình Runtime tương ứng với phiên bản triển khai.

Sau khi khởi động, người vận hành có thể theo dõi thông tin trên Terminal để kiểm tra trạng thái của các thiết bị ngoại vi, mô hình AI và chức năng cảnh báo.

Các thư viện, đường dẫn mô hình, cấu hình và lệnh khởi chạy cần được thiết lập phù hợp với phiên bản triển khai.

## VII. Testing and Evaluation

### Functional Testing

| STT | Kịch bản kiểm thử | Mục tiêu |
| :---: | --- | --- |
| 1 | Không có trẻ trong khu vực giám sát | Kiểm tra Baby Gate và Unknown Policy |
| 2 | Có trẻ trong khu vực giám sát | Kiểm tra khả năng phát hiện đối tượng |
| 3 | Trẻ ở tư thế không nằm sấp | Kiểm tra nhận diện SAFE |
| 4 | Trẻ ở tư thế nằm sấp | Kiểm tra nhận diện PRONE |
| 5 | Vùng mặt không bị che phủ | Kiểm tra nhận diện CLEAR |
| 6 | Vùng mặt bị che phủ | Kiểm tra nhận diện COVERED |
| 7 | Xuất hiện tiếng khóc | Kiểm tra Cry Detection |
| 8 | Xuất hiện âm thanh môi trường | Kiểm tra khả năng phân biệt âm thanh |
| 9 | Điều kiện thiếu sáng | Kiểm tra camera và nguồn chiếu sáng hồng ngoại |
| 10 | Gửi thông báo Telegram | Kiểm tra kênh cảnh báo chính |
| 11 | Xác nhận cảnh báo | Kiểm tra cơ chế ACK |
| 12 | Kích hoạt cảnh báo dự phòng | Kiểm tra chức năng gửi SMS |
| 13 | Kích hoạt White Noise | Kiểm tra chức năng phát âm thanh |
| 14 | Ghi nhận sự kiện | Kiểm tra lưu trữ SQLite |
| 15 | Tích hợp toàn hệ thống | Kiểm tra sự phối hợp giữa các thành phần |

### Model Evaluation

Các mô hình AI được đánh giá dựa trên những tiêu chí phù hợp với từng bài toán:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion Matrix.
- Inference Time.

Bên cạnh hiệu quả nhận diện, quá trình đánh giá còn xem xét khả năng triển khai mô hình và đáp ứng yêu cầu xử lý trên nền tảng Raspberry Pi 4.

### System Evaluation

Hệ thống được kiểm thử trên phần cứng thực tế nhằm đánh giá khả năng thu nhận dữ liệu, thực thi các mô hình AI, xác nhận trạng thái, gửi cảnh báo và lưu trữ sự kiện.

Ngoài các kịch bản kiểm thử chức năng, hệ thống cũng được thử nghiệm với trẻ trong môi trường thực tế thuộc phạm vi nghiên cứu của đề tài.

## VIII. Project Results

- [x] Xây dựng nguyên mẫu hệ thống trên Raspberry Pi 4.
- [x] Tích hợp camera và các thiết bị ngoại vi.
- [x] Triển khai mô hình AI trực tiếp trên thiết bị nhúng.
- [x] Phát hiện và xác nhận đối tượng trẻ.
- [x] Trích xuất ROI và các điểm đặc trưng cơ thể.
- [x] Nhận diện tư thế ngủ.
- [x] Phát hiện tình trạng che phủ vùng mặt.
- [x] Nhận diện tiếng khóc.
- [x] Xây dựng cơ chế xác nhận trạng thái theo thời gian.
- [x] Xây dựng Baby Gate và Unknown Policy.
- [x] Hỗ trợ giám sát trong điều kiện thiếu sáng.
- [x] Gửi và xác nhận cảnh báo qua Telegram.
- [x] Tích hợp kênh SMS dự phòng qua SIM7600CE.
- [x] Điều khiển phát âm thanh White Noise.
- [x] Lưu trữ sự kiện bằng SQLite.
- [x] Tích hợp và kiểm thử toàn hệ thống.
- [x] Thử nghiệm hệ thống trong môi trường thực tế.

## IX. Limitations and Future Work

### Limitations

Mặc dù đã hoàn thiện nguyên mẫu tích hợp, hệ thống vẫn còn một số hạn chế:

- Hiệu quả nhận diện phụ thuộc vào góc đặt camera, điều kiện chiếu sáng và mức độ che khuất của đối tượng.
- Bộ dữ liệu chưa bao phủ toàn bộ các tình huống có thể xuất hiện trong thực tế.
- Tài nguyên tính toán trên Raspberry Pi 4 còn giới hạn.
- Chất lượng thu nhận âm thanh có thể bị ảnh hưởng bởi tiếng ồn môi trường.
- Khả năng gửi cảnh báo phụ thuộc vào trạng thái kết nối của các kênh truyền thông.
- Cần tiếp tục đánh giá độ ổn định trong quá trình vận hành dài hạn.

### Future Work

- [ ] Mở rộng bộ dữ liệu huấn luyện và kiểm thử.
- [ ] Nâng cao độ chính xác và tính ổn định của các mô hình AI.
- [ ] Tối ưu thời gian suy luận và mức sử dụng tài nguyên.
- [ ] Nghiên cứu các kỹ thuật lượng tử hóa mô hình.
- [ ] Mở rộng phạm vi nhận diện các tình huống tiềm ẩn nguy cơ.
- [ ] Tự động hóa quá trình khởi động hệ thống.
- [ ] Xây dựng cơ chế tự động phục hồi khi xảy ra lỗi.
- [ ] Nâng cao khả năng giám sát và chẩn đoán trạng thái thiết bị.
- [ ] Cải tiến thiết kế cơ khí và bố trí phần cứng.
- [ ] Xây dựng giao diện quản lý và theo dõi lịch sử giám sát.
- [ ] Mở rộng đánh giá hệ thống trong quá trình vận hành dài hạn.

## References

- [Raspberry Pi Documentation](https://www.raspberrypi.com/documentation/)
- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose)
- [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
- [YAMNet](https://www.tensorflow.org/hub/tutorials/yamnet)
- [ONNX Runtime](https://onnxruntime.ai/)
- [TensorFlow Lite](https://www.tensorflow.org/lite)
- [OpenCV](https://docs.opencv.org/)
- [Telegram Bot API](https://core.telegram.org/bots/api)
- [SQLite Documentation](https://www.sqlite.org/docs.html)

## Contact & Support

**Trieu Ha Giang - Embedded Systems Engineering Student**

Academy of Cryptography Techniques (ACT), Vietnam.

```
Thank you for visiting this repository.

If you have any questions or feedback about the embedded system,
AI models, software architecture, or system implementation,
feel free to reach out directly.
```

> **Note:** This project was developed as a graduation thesis. Some datasets, private configuration files, sensitive information, and deployment-specific resources are not included in this public repository.

> **Disclaimer:** This system is a research prototype, not a certified medical device. It is not intended to replace direct caregiver supervision or professional medical monitoring.

**My contact:**

📧 [trieuhagiang1312@gmail.com](mailto:trieuhagiang1312@gmail.com)
