
# BABY SLEEP SAFETY MONITOR

![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%204-C51A4A?logo=raspberrypi&logoColor=white)
![Language](https://img.shields.io/badge/Language-Python-3776AB?logo=python&logoColor=white)
![OS](https://img.shields.io/badge/OS-Linux-FCC624?logo=linux&logoColor=black)
![AI](https://img.shields.io/badge/AI-Edge%20AI-007ACC)
![YOLO](https://img.shields.io/badge/Vision-YOLO-00BFFF)
![RTMPose](https://img.shields.io/badge/Pose-RTMPose--m-8A2BE2)
![ONNX](https://img.shields.io/badge/Inference-ONNX-005CED)
![TFLite](https://img.shields.io/badge/Audio-TensorFlow%20Lite-FF6F00)
![Database](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)
![Telegram](https://img.shields.io/badge/Alert-Telegram-26A5E4?logo=telegram&logoColor=white)
![SIM7600](https://img.shields.io/badge/Communication-SIM7600CE-008000)

## THIẾT KẾ HỆ THỐNG GIÁM SÁT AN TOÀN GIẤC NGỦ VÀ CẢNH BÁO CHO TRẺ SƠ SINH

> Đồ án tốt nghiệp — Chuyên ngành Phát triển hệ thống nhúng — Học viện Kỹ thuật Mật mã.

Hệ thống giám sát an toàn giấc ngủ cho trẻ sơ sinh ứng dụng công nghệ **Edge AI trên nền tảng Raspberry Pi 4**, kết hợp xử lý hình ảnh, xử lý âm thanh và truyền thông IoT nhằm phát hiện các tình huống tiềm ẩn nguy cơ trong quá trình trẻ ngủ, đồng thời gửi cảnh báo đến người chăm sóc.

Toàn bộ quá trình suy luận AI được thực hiện trực tiếp trên thiết bị nhúng, không phụ thuộc vào máy chủ xử lý AI từ xa.

<p align="center">
    <img src="docs/images/san_pham.png" width="850">
</p>

<p align="center">
    <i>Nguyên mẫu hệ thống giám sát an toàn giấc ngủ cho trẻ sơ sinh</i>
</p>

## VIDEO DEMO

Video trình diễn quá trình lắp đặt, khởi động, vận hành, nhận diện các trạng thái giám sát và gửi cảnh báo của hệ thống.

<!-- Bổ sung đường dẫn video demo tại đây -->

## MỤC LỤC

- [I. Giới thiệu](#i-giới-thiệu)
- [II. Thiết kế phần cứng](#ii-thiết-kế-phần-cứng)
- [III. Thiết kế phần mềm](#iii-thiết-kế-phần-mềm)
- [IV. Kiến trúc hệ thống](#iv-kiến-trúc-hệ-thống)
- [V. Các chức năng chính](#v-các-chức-năng-chính)
- [VI. Nguyên lý hoạt động](#vi-nguyên-lý-hoạt-động)
- [VII. Cấu trúc thư mục](#vii-cấu-trúc-thư-mục)
- [VIII. Hướng dẫn triển khai](#viii-hướng-dẫn-triển-khai)
- [IX. Kiểm thử và đánh giá](#ix-kiểm-thử-và-đánh-giá)
- [X. Kết quả đạt được](#x-kết-quả-đạt-được)
- [XI. Hạn chế](#xi-hạn-chế)
- [XII. Hướng phát triển](#xii-hướng-phát-triển)

---

## I. GIỚI THIỆU

### 1. Đặt vấn đề

Trong quá trình ngủ, trẻ sơ sinh có thể xuất hiện những tình huống tiềm ẩn nguy cơ như nằm sấp, vùng mặt bị che phủ bởi chăn, gối hoặc các vật thể xung quanh. Bên cạnh đó, tiếng khóc cũng là một tín hiệu cần được người chăm sóc quan tâm.

Việc giám sát liên tục bằng phương pháp thủ công có thể gặp nhiều hạn chế, đặc biệt vào ban đêm hoặc khi người chăm sóc không có mặt trực tiếp tại khu vực giám sát.

Đề tài hướng đến xây dựng một hệ thống giám sát tự động, không tiếp xúc trực tiếp với cơ thể trẻ, có khả năng xử lý dữ liệu ngay trên thiết bị nhúng và gửi cảnh báo từ xa.

### 2. Mục tiêu đề tài

- Thiết kế hệ thống giám sát trên nền tảng Raspberry Pi 4.
- Phát hiện và xác nhận sự xuất hiện của trẻ trong khung hình.
- Nhận diện tư thế ngủ, đặc biệt là tư thế nằm sấp.
- Phát hiện tình trạng vùng mặt bị che phủ.
- Nhận diện tiếng khóc thông qua xử lý âm thanh và học sâu.
- Hỗ trợ giám sát trong điều kiện thiếu sáng.
- Xây dựng cơ chế xác nhận trạng thái theo thời gian.
- Gửi cảnh báo từ xa thông qua Telegram.
- Hỗ trợ xác nhận cảnh báo từ người chăm sóc.
- Gửi SMS cảnh báo dự phòng thông qua module SIM7600CE.
- Phát âm thanh White Noise theo chính sách điều khiển.
- Lưu trữ thông tin sự kiện phục vụ theo dõi và truy xuất.

### 3. Công nghệ sử dụng

| Lĩnh vực | Công nghệ |
| --- | --- |
| Embedded Systems | Raspberry Pi 4 |
| Operating System | Raspberry Pi OS / Linux |
| Programming Language | Python |
| Object Detection | YOLO |
| Pose Estimation | RTMPose-m |
| Audio Classification | YAMNet |
| AI Deployment | ONNX Runtime, TensorFlow Lite |
| Image Processing | OpenCV |
| Audio Acquisition | ALSA |
| Remote Notification | Telegram Bot API |
| Cellular Communication | SIM7600CE, AT Commands |
| Hardware Interface | CSI, USB, USB Serial |
| Database | SQLite |
| Version Control | Git, GitHub |

---

## II. THIẾT KẾ PHẦN CỨNG

### 1. Danh sách linh kiện

| STT | Linh kiện | Chức năng | Giao tiếp |
| :---: | --- | --- | :---: |
| 1 | Raspberry Pi 4 | Bộ xử lý trung tâm | - |
| 2 | Raspberry Pi Camera NoIR V2 | Thu nhận hình ảnh | CSI |
| 3 | LED hồng ngoại 850 nm | Chiếu sáng trong môi trường thiếu sáng | Nguồn độc lập |
| 4 | USB Microphone | Thu nhận âm thanh | USB |
| 5 | USB Speaker | Phát âm thanh White Noise | USB |
| 6 | SIM7600CE 4G HAT | Gửi SMS cảnh báo dự phòng | USB |
| 7 | Nguồn cấp và giá đỡ | Cấp nguồn, cố định phần cứng | - |

### 2. Raspberry Pi 4

Raspberry Pi 4 đóng vai trò bộ xử lý trung tâm, thực hiện các nhiệm vụ:

- Thu nhận dữ liệu hình ảnh và âm thanh.
- Tiền xử lý dữ liệu đầu vào.
- Thực thi các mô hình AI.
- Phân tích và xác nhận trạng thái giám sát.
- Điều phối các chức năng cảnh báo.
- Giao tiếp với module SIM7600CE.
- Điều khiển phát âm thanh.
- Lưu trữ thông tin sự kiện.

Việc sử dụng Raspberry Pi 4 cho phép triển khai toàn bộ quá trình suy luận AI trực tiếp trên nền tảng Embedded Linux.

### 3. Raspberry Pi Camera NoIR V2

Camera NoIR V2 được sử dụng để thu nhận hình ảnh phục vụ các chức năng Computer Vision.

**Thông số và đặc điểm chính:**

- Cảm biến Sony IMX219.
- Độ phân giải cảm biến 8 MP.
- Kết nối thông qua giao tiếp CSI.
- Không sử dụng bộ lọc loại bỏ ánh sáng hồng ngoại.
- Hỗ trợ quan sát trong điều kiện thiếu sáng khi kết hợp với nguồn chiếu sáng hồng ngoại.

Camera được bố trí tại vị trí phù hợp để quan sát khu vực giám sát của trẻ.

### 4. LED hồng ngoại

Hệ thống sử dụng nguồn chiếu sáng hồng ngoại nhằm hỗ trợ camera thu nhận hình ảnh trong môi trường thiếu sáng.

| Thông số | Giá trị |
| --- | --- |
| Bước sóng | 850 nm |
| Điện áp | 5 V |
| Công suất danh định | 3 W |
| Phương thức cấp nguồn | Nguồn độc lập |

LED hồng ngoại được cấp nguồn riêng, không lấy nguồn trực tiếp từ chân GPIO của Raspberry Pi.

### 5. USB Microphone

Microphone được sử dụng để thu nhận âm thanh từ môi trường giám sát.

Dữ liệu âm thanh được chuyển đến pipeline xử lý tín hiệu và mô hình học sâu để phân biệt tiếng khóc với các âm thanh khác trong môi trường.

### 6. USB Speaker

Loa được sử dụng để phát âm thanh White Noise khi các điều kiện kích hoạt của hệ thống được đáp ứng.

Quá trình phát âm thanh được điều phối bởi phần mềm nhằm hạn chế kích hoạt không phù hợp trong quá trình giám sát.

### 7. SIM7600CE 4G HAT

Module SIM7600CE cung cấp kênh truyền thông qua mạng di động, phục vụ chức năng gửi SMS cảnh báo dự phòng.

Raspberry Pi giao tiếp với module thông qua USB Serial và sử dụng tập lệnh AT để thực hiện:

- Kiểm tra trạng thái module.
- Kiểm tra trạng thái SIM.
- Kiểm tra trạng thái kết nối mạng di động.
- Thiết lập chế độ SMS.
- Gửi tin nhắn cảnh báo.
- Phân tích phản hồi từ module.

### 8. Sơ đồ kết nối phần cứng

```mermaid
flowchart LR
    CAM["Camera NoIR V2"] -->|CSI| PI["Raspberry Pi 4"]
    MIC["USB Microphone"] -->|USB| PI
    PI -->|USB| SPK["USB Speaker"]
    PI <-->|USB Serial| SIM["SIM7600CE"]
    SIM --> NET["Mạng di động"]
    PI <-->|Internet| TG["Telegram"]
    PSU["Nguồn độc lập"] --> IR["LED IR 850 nm"]
    IR -. Chiếu sáng .-> SCENE["Khu vực giám sát"]
    SCENE --> CAM
```

---

## III. THIẾT KẾ PHẦN MỀM

### 1. Tổng quan

Phần mềm được thiết kế theo hướng module hóa, phân chia thành các thành phần chức năng nhằm thuận tiện cho quá trình phát triển, tích hợp, kiểm thử và bảo trì.

| Module | Chức năng |
| --- | --- |
| Camera Acquisition | Thu nhận dữ liệu hình ảnh |
| Audio Acquisition | Thu nhận dữ liệu âm thanh |
| Baby Detection | Phát hiện đối tượng trẻ |
| Baby Gate | Xác nhận đối tượng giám sát hợp lệ |
| ROI Extraction | Trích xuất vùng ảnh cần phân tích |
| Pose Estimation | Trích xuất các điểm đặc trưng cơ thể |
| Posture Recognition | Nhận diện tư thế ngủ |
| Face Coverage Detection | Phát hiện che phủ vùng mặt |
| Cry Detection | Nhận diện tiếng khóc |
| Temporal Validation | Xác nhận trạng thái theo thời gian |
| Event Decision | Phân tích và quyết định sự kiện |
| Alert Management | Điều phối cảnh báo |
| SMS Communication | Giao tiếp và gửi SMS |
| Audio Playback | Điều khiển phát White Noise |
| Database Logging | Lưu trữ thông tin sự kiện |
| System Runtime | Điều phối hoạt động toàn hệ thống |

### 2. Các mô hình AI

| Thành phần | Mô hình / Công nghệ | Chức năng |
| --- | --- | --- |
| Baby Detection | YOLO | Phát hiện vị trí của trẻ trong khung hình |
| Pose Estimation | RTMPose-m | Trích xuất các điểm đặc trưng cơ thể |
| Posture Recognition | Mô hình phân loại tư thế | Phân tích tư thế ngủ |
| Face Coverage Detection | Mô hình thị giác máy tính | Phân tích trạng thái che phủ vùng mặt |
| Cry Detection | YAMNet-based Model | Phân loại âm thanh tiếng khóc |

### 3. Triển khai Edge AI

Các mô hình AI được chuyển đổi và triển khai trên Raspberry Pi 4 thông qua các định dạng và công cụ phù hợp:

- ONNX.
- ONNX Runtime.
- TensorFlow Lite.

Việc triển khai AI trực tiếp trên thiết bị mang lại các ưu điểm:

- Không cần gửi dữ liệu liên tục đến máy chủ AI.
- Giảm phụ thuộc vào kết nối Internet trong quá trình nhận diện.
- Hạn chế truyền dữ liệu hình ảnh và âm thanh ra bên ngoài.
- Giảm chi phí triển khai máy chủ.
- Phù hợp với kiến trúc hệ thống nhúng độc lập.

### 4. System Runtime

System Runtime đóng vai trò điều phối các thành phần phần mềm trong quá trình hệ thống hoạt động.

Các nhiệm vụ chính:

- Khởi tạo thiết bị và nạp mô hình AI.
- Điều phối quá trình thu nhận dữ liệu hình ảnh và âm thanh.
- Tổng hợp kết quả suy luận từ các mô hình.
- Quản lý trạng thái giám sát.
- Áp dụng cơ chế xác nhận theo thời gian.
- Điều phối cảnh báo Telegram và SMS.
- Quản lý phát âm thanh White Noise.
- Ghi nhận thông tin sự kiện vào cơ sở dữ liệu.

---

## IV. KIẾN TRÚC HỆ THỐNG

### 1. Kiến trúc tổng thể

Hệ thống được chia thành bốn lớp chức năng chính:

| Lớp | Chức năng |
| --- | --- |
| Data Acquisition | Thu nhận hình ảnh và âm thanh |
| AI Processing | Tiền xử lý và suy luận AI |
| Decision & Control | Xác nhận trạng thái và quyết định sự kiện |
| Notification & Storage | Cảnh báo, phát âm thanh và lưu trữ |

```mermaid
flowchart TD
    subgraph INPUT["DATA ACQUISITION"]
        CAM["Camera NoIR V2"]
        MIC["USB Microphone"]
    end

    subgraph AI["EDGE AI PROCESSING - RASPBERRY PI 4"]
        CAM --> BABY["YOLO Baby Detection"]
        BABY --> GATE["Baby Gate"]
        GATE --> ROI["ROI Extraction"]

        ROI --> POSE["RTMPose-m"]
        POSE --> POSTURE["Posture Recognition"]

        ROI --> HEAD["Head ROI"]
        HEAD --> FACE["Face Coverage Detection"]

        POSTURE --> VIS["Visual Temporal Validation"]
        FACE --> VIS

        MIC --> AUDIO["Audio Preprocessing"]
        AUDIO --> CRY["YAMNet-based Cry Detection"]
        CRY --> AT["Audio Temporal Validation"]

        VIS --> EVENT["Event Decision"]
        AT --> EVENT
    end

    subgraph OUTPUT["NOTIFICATION AND STORAGE"]
        EVENT --> DB[("SQLite Database")]
        EVENT --> TG["Telegram Alert"]
        EVENT --> SPK["White Noise Control"]

        TG --> ACK["Caregiver Acknowledgement"]
        TG -. SMS Fallback .-> SIM["SIM7600CE"]
        SIM --> SMS["SMS Alert"]
    end
```

### 2. Luồng xử lý hình ảnh

```mermaid
flowchart TD
    A["Thu nhận khung hình"] --> B["YOLO Baby Detection"]
    B --> C{"Trẻ hợp lệ?"}

    C -->|Không| D["UNKNOWN"]
    D --> A

    C -->|Có| E["Trích xuất ROI chứa trẻ"]

    E --> F["RTMPose-m"]
    F --> G["Phân tích tư thế ngủ"]

    E --> H["Xác định Head ROI"]
    H --> I["Phân tích che phủ vùng mặt"]

    G --> J["Tổng hợp kết quả"]
    I --> J

    J --> K["Xác nhận trạng thái theo thời gian"]
    K --> L["Cập nhật trạng thái giám sát"]
```

### 3. Luồng xử lý âm thanh

```mermaid
flowchart LR
    A["USB Microphone"] --> B["Audio Capture"]
    B --> C["Audio Preprocessing"]
    C --> D["Cry Detection Model"]
    D --> E["Temporal Validation"]
    E --> F["Event Decision"]
```

---

## V. CÁC CHỨC NĂNG CHÍNH

### 1. Phát hiện trẻ — Baby Detection

Mô hình YOLO được sử dụng để phát hiện đối tượng trẻ trong khung hình do camera thu nhận.

Kết quả của mô hình bao gồm:

- Tọa độ Bounding Box.
- Độ tin cậy của đối tượng.
- Thông tin lớp đối tượng.

<p align="center">
    <img src="docs/images/baby_detect.png" width="650">
</p>

<p align="center">
    <i>Kết quả phát hiện đối tượng trẻ bằng mô hình YOLO</i>
</p>

Hệ thống áp dụng cơ chế **Baby Gate** nhằm xác nhận đối tượng giám sát hợp lệ trước khi thực hiện các bước phân tích chuyên sâu.

Sau khi đối tượng được xác nhận, tọa độ Bounding Box được sử dụng để trích xuất vùng ảnh ROI (Region of Interest).

Việc trích xuất ROI giúp:

- Tập trung xử lý vào đối tượng cần giám sát.
- Hạn chế ảnh hưởng của nền và vật thể xung quanh.
- Chuẩn bị dữ liệu đầu vào cho các mô hình tiếp theo.
- Giảm lượng thông tin không cần thiết trong quá trình xử lý.

Khi không đủ thông tin để xác nhận đối tượng, hệ thống áp dụng **Unknown Policy**, tránh mặc định kết luận trẻ đang ở trạng thái an toàn.

### 2. Trích xuất các điểm đặc trưng cơ thể — Pose Estimation

RTMPose-m được sử dụng để trích xuất các điểm đặc trưng (Keypoints) trên cơ thể trẻ.

Các điểm đặc trưng cung cấp thông tin về cấu trúc cơ thể, vị trí tương đối giữa các bộ phận và đặc điểm tư thế của đối tượng.

<p align="center">
    <img src="docs/images/rtmpose_results.png" width="850">
</p>

<p align="center">
    <i>Minh họa kết quả trích xuất các điểm đặc trưng bằng RTMPose-m</i>
</p>

Kết quả trích xuất đặc trưng được sử dụng để hỗ trợ quá trình phân tích tư thế ngủ, thay vì chỉ dựa trên thông tin hình ảnh tổng thể.

### 3. Nhận diện tư thế ngủ — Sleep Posture Recognition

Hệ thống phân tích thông tin hình ảnh và các đặc trưng cơ thể nhằm nhận diện tư thế ngủ của trẻ.

Các trạng thái giám sát:

| Trạng thái | Ý nghĩa |
| :---: | --- |
| SAFE | Nhận diện được tư thế không nằm sấp thuộc các lớp mô hình hỗ trợ |
| PRONE | Phát hiện tư thế nằm sấp |
| UNKNOWN | Chưa đủ thông tin để xác định tư thế |

Kết quả nhận diện được tổng hợp trên chuỗi 5 khung hình nhằm hạn chế ảnh hưởng của nhiễu, sai số mô hình và chuyển động tức thời.

Việc lựa chọn chuỗi 5 khung hình hướng đến sự cân bằng giữa:

- Độ ổn định của kết quả nhận diện.
- Độ trễ phát hiện trạng thái.
- Khả năng đáp ứng của hệ thống.
- Tài nguyên tính toán trên Raspberry Pi 4.

Trạng thái SAFE chỉ thể hiện kết quả phân loại tư thế trong phạm vi của mô hình, không khẳng định trẻ hoàn toàn an toàn về mặt y tế.

### 4. Xác định vùng đầu — Head ROI Extraction

Sau khi xác định được đối tượng cần giám sát, hệ thống tiếp tục xác định vùng ảnh chứa đầu của trẻ.

<p align="center">
    <img src="docs/images/roi_head.png" width="850">
</p>

<p align="center">
    <i>Kết quả xác định và trích xuất vùng Head ROI</i>
</p>

Head ROI được sử dụng để tập trung phân tích khu vực liên quan trực tiếp đến trạng thái che phủ vùng mặt.

Việc giới hạn vùng xử lý giúp hạn chế ảnh hưởng của phần thân, nền ảnh và các vật thể không liên quan.

### 5. Phát hiện che phủ vùng mặt — Face Coverage Detection

Chức năng này được xây dựng nhằm nhận diện tình trạng vùng mặt của trẻ có khả năng bị che phủ bởi chăn, gối hoặc các vật thể khác.

<p align="center">
    <img src="docs/images/face_covered.png" width="850">
</p>

<p align="center">
    <i>Minh họa kết quả nhận diện tình trạng che phủ vùng mặt</i>
</p>

Các trạng thái giám sát:

| Trạng thái | Ý nghĩa |
| :---: | --- |
| CLEAR | Không phát hiện tình trạng che phủ vùng mặt |
| COVERED | Phát hiện tình trạng vùng mặt có khả năng bị che phủ |
| UNKNOWN | Chưa đủ thông tin để xác định trạng thái |

Kết quả nhận diện được xác nhận theo thời gian trước khi tạo sự kiện cảnh báo.

Chức năng này đánh giá trạng thái che phủ dựa trên dữ liệu hình ảnh, không trực tiếp đo nhịp thở hoặc các chỉ số sinh tồn của trẻ.

### 6. Phát hiện tiếng khóc — Cry Detection

Dữ liệu âm thanh được thu nhận liên tục thông qua USB Microphone và đưa vào pipeline xử lý âm thanh.

Hệ thống sử dụng mô hình phân loại tiếng khóc dựa trên YAMNet, được triển khai dưới định dạng TensorFlow Lite trên Raspberry Pi 4.

**Cấu hình thu nhận âm thanh:**

| Thông số | Giá trị |
| --- | --- |
| Sample Rate | 16 kHz |
| Audio Channel | Mono |
| Sample Format | Signed 16-bit PCM |
| Audio Interface | ALSA |
| Deployment Format | TensorFlow Lite |

**Pipeline xử lý:**

1. Thu nhận tín hiệu âm thanh.
2. Chuẩn hóa dữ liệu âm thanh.
3. Tiền xử lý và trích xuất đặc trưng.
4. Thực hiện suy luận mô hình.
5. Đánh giá độ tin cậy của kết quả.
6. Xác nhận trạng thái theo thời gian.
7. Cập nhật trạng thái tiếng khóc.

| Trạng thái | Ý nghĩa |
| :---: | --- |
| CRY | Phát hiện tiếng khóc |
| NO CRY | Không phát hiện tiếng khóc |

### 7. Xác nhận trạng thái theo thời gian — Temporal Validation

Kết quả suy luận tại một thời điểm có thể bị ảnh hưởng bởi:

- Nhiễu hình ảnh và âm thanh.
- Thay đổi điều kiện chiếu sáng.
- Chuyển động của đối tượng.
- Che khuất tạm thời.
- Sai số của mô hình AI.

Do đó, hệ thống không chỉ dựa trên kết quả suy luận đơn lẻ mà còn tổng hợp kết quả trong một khoảng quan sát.

Cơ chế xác nhận trạng thái theo thời gian giúp:

- Hạn chế cảnh báo sai.
- Tăng tính ổn định của kết quả nhận diện.
- Phân biệt trạng thái ổn định với thay đổi tức thời.
- Hạn chế việc kích hoạt cảnh báo liên tục không cần thiết.

### 8. Cảnh báo qua Telegram — Telegram Alert

Telegram được sử dụng làm kênh cảnh báo từ xa chính của hệ thống.

Khi phát hiện sự kiện cần cảnh báo, hệ thống gửi thông báo đến người chăm sóc thông qua Telegram Bot API.

Nội dung thông báo có thể bao gồm:

- Loại sự kiện.
- Thời điểm phát hiện.
- Thông tin trạng thái giám sát.
- Hình ảnh tại thời điểm xảy ra sự kiện đối với các sự kiện hình ảnh phù hợp.

<p align="center">
    <img src="docs/images/telegram_alert.png" width="850">
</p>

<p align="center">
    <i>Kết quả gửi cảnh báo và xác nhận cảnh báo qua Telegram</i>
</p>

Hệ thống hỗ trợ cơ chế **Acknowledgement (ACK)**, cho phép người chăm sóc xác nhận sau khi tiếp nhận thông báo.

Thông tin xác nhận được sử dụng trong quá trình quản lý sự kiện và điều phối cảnh báo dự phòng.

### 9. Cảnh báo SMS dự phòng — SMS Fallback

Bên cạnh Telegram, hệ thống tích hợp module SIM7600CE nhằm cung cấp kênh cảnh báo SMS thông qua mạng di động.

Khi điều kiện cảnh báo dự phòng được đáp ứng, hệ thống thực hiện gửi SMS đến số điện thoại đã được cấu hình.

<p align="center">
    <img src="docs/images/sms_alert.png" width="750">
</p>

<p align="center">
    <i>Kết quả gửi tin nhắn SMS cảnh báo dự phòng</i>
</p>

Cơ chế SMS Fallback giúp bổ sung một phương thức tiếp cận người chăm sóc khi kênh cảnh báo chính không đáp ứng yêu cầu.

Quá trình truyền nhận giữa Raspberry Pi và SIM7600CE được thực hiện thông qua USB Serial và tập lệnh AT.

```mermaid
flowchart TD
    A["Sự kiện cần cảnh báo"] --> B["Gửi Telegram"]
    B --> C["Theo dõi trạng thái cảnh báo"]
    C --> D{"Cần kích hoạt SMS dự phòng?"}

    D -->|Không| E["Tiếp tục giám sát"]
    D -->|Có| F["SIM7600CE"]
    F --> G["Gửi SMS"]
    G --> H["Ghi nhận kết quả"]
    H --> E
```

### 10. Phát âm thanh White Noise

Hệ thống hỗ trợ phát âm thanh White Noise thông qua USB Speaker nhằm hỗ trợ quá trình chăm sóc trẻ.

Chức năng được điều phối bởi System Runtime dựa trên trạng thái giám sát và các điều kiện kích hoạt.

Việc nhận diện tiếng khóc không đồng nghĩa với việc White Noise luôn được kích hoạt. Hệ thống còn xem xét các điều kiện điều khiển và trạng thái liên quan nhằm hạn chế phát âm thanh không phù hợp.

### 11. Lưu trữ sự kiện — Event Logging

SQLite được sử dụng để lưu trữ thông tin sự kiện trực tiếp trên Raspberry Pi.

Thông tin ghi nhận phục vụ các mục đích:

- Theo dõi lịch sử hoạt động.
- Truy xuất các sự kiện đã phát hiện.
- Theo dõi quá trình gửi cảnh báo.
- Hỗ trợ phân tích và đánh giá hệ thống.
- Hỗ trợ quá trình kiểm thử và gỡ lỗi.

Hệ thống cũng hỗ trợ lưu hình ảnh tại thời điểm phát hiện các sự kiện hình ảnh phù hợp.

### 12. Giám sát trong điều kiện thiếu sáng

Hệ thống kết hợp Camera NoIR V2 với nguồn chiếu sáng hồng ngoại 850 nm nhằm hỗ trợ thu nhận hình ảnh trong môi trường thiếu sáng.

Khả năng này giúp mở rộng phạm vi hoạt động của hệ thống, đặc biệt trong quá trình giám sát giấc ngủ vào ban đêm.

---

## VI. NGUYÊN LÝ HOẠT ĐỘNG

### 1. Khởi tạo hệ thống

Khi chương trình được khởi chạy, hệ thống thực hiện các công việc khởi tạo:

1. Đọc thông tin cấu hình.
2. Khởi tạo camera.
3. Khởi tạo thiết bị thu và phát âm thanh.
4. Nạp các mô hình AI.
5. Khởi tạo thành phần truyền thông Telegram.
6. Kiểm tra module truyền thông SMS.
7. Khởi tạo cơ sở dữ liệu.
8. Chuyển sang trạng thái giám sát.

### 2. Quá trình giám sát

Sau khi hoàn tất quá trình khởi tạo, hệ thống thực hiện thu nhận và xử lý dữ liệu hình ảnh, âm thanh.

Nhánh xử lý hình ảnh đảm nhiệm:

- Phát hiện trẻ.
- Xác nhận đối tượng giám sát.
- Trích xuất ROI.
- Trích xuất các điểm đặc trưng cơ thể.
- Nhận diện tư thế ngủ.
- Phát hiện che phủ vùng mặt.

Nhánh xử lý âm thanh đảm nhiệm:

- Thu nhận tín hiệu âm thanh.
- Tiền xử lý dữ liệu.
- Nhận diện tiếng khóc.
- Xác nhận trạng thái âm thanh.

Kết quả từ các nhánh được đưa đến thành phần quản lý trạng thái và quyết định sự kiện.

### 3. Quá trình xử lý sự kiện

Khi phát hiện sự kiện đã được xác nhận, hệ thống thực hiện các hành động phù hợp với loại sự kiện và chính sách điều khiển:

- Cập nhật trạng thái giám sát.
- Ghi nhận thông tin sự kiện.
- Lưu hình ảnh đối với các sự kiện phù hợp.
- Gửi thông báo Telegram.
- Theo dõi trạng thái xác nhận cảnh báo.
- Gửi SMS dự phòng khi cần thiết.
- Điều phối chức năng phát White Noise.

### 4. Lưu đồ hoạt động tổng quát

```mermaid
flowchart TD
    START(["Bắt đầu"]) --> INIT["Khởi tạo hệ thống"]
    INIT --> INPUT["Thu nhận hình ảnh và âm thanh"]
    INPUT --> AI["Thực hiện suy luận AI"]
    AI --> VALID["Xác nhận trạng thái"]
    VALID --> EVENT{"Có sự kiện cần xử lý?"}

    EVENT -->|Không| INPUT
    EVENT -->|Có| LOG["Ghi nhận sự kiện"]

    LOG --> POLICY["Áp dụng chính sách điều khiển"]
    POLICY --> ALERT["Điều phối cảnh báo"]
    POLICY --> AUDIO["Điều phối White Noise"]

    ALERT --> TG["Telegram"]
    TG --> CHECK{"Cần SMS dự phòng?"}

    CHECK -->|Có| SMS["Gửi SMS qua SIM7600CE"]
    CHECK -->|Không| INPUT

    SMS --> INPUT
    AUDIO --> INPUT
```

Các lưu đồ trên mô tả kiến trúc logic và nguyên lý điều phối của hệ thống. Quá trình thu nhận dữ liệu, suy luận và xử lý cảnh báo không nhất thiết phải thực hiện tuần tự hoặc chặn lẫn nhau trong chương trình.

---

## VII. CẤU TRÚC THƯ MỤC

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
│   │   ├── baby_detect.png
│   │   ├── face_covered.png
│   │   ├── roi_head.png
│   │   ├── rtmpose_results.png
│   │   ├── san_pham.png
│   │   ├── sms_alert.png
│   │   └── telegram_alert.png
│   │
│   └── DATASETS_AND_MODELS.md
│
├── models/
│
├── src/
│
├── .gitattributes
├── .gitignore
└── README.md
```

| Thư mục / File | Mô tả |
| --- | --- |
| `configs/` | Các tệp cấu hình phục vụ phát triển và huấn luyện |
| `datasets/` | Dữ liệu và tài nguyên liên quan đến bộ dữ liệu |
| `docs/` | Tài liệu kỹ thuật của dự án |
| `docs/images/` | Hình ảnh hệ thống và kết quả thực nghiệm |
| `models/` | Các mô hình AI phục vụ phát triển và triển khai |
| `src/` | Mã nguồn xử lý, phát triển và tích hợp hệ thống |
| `.gitattributes` | Cấu hình thuộc tính tệp trong Git |
| `.gitignore` | Danh sách tệp và thư mục không đưa lên Git |
| `README.md` | Tài liệu giới thiệu tổng quan dự án |

Repository công khai lưu trữ các thành phần mã nguồn và tài nguyên phục vụ quá trình nghiên cứu, phát triển và tích hợp hệ thống.

Một số dữ liệu riêng tư, thông tin cấu hình bảo mật và tài nguyên triển khai nội bộ không được công khai.

---

## VIII. HƯỚNG DẪN TRIỂN KHAI

### 1. Yêu cầu môi trường

**Hardware Requirements:**

- Raspberry Pi 4.
- Raspberry Pi Camera NoIR V2.
- LED hồng ngoại 850 nm.
- USB Microphone.
- USB Speaker.
- SIM7600CE 4G HAT.
- Nguồn cấp tương ứng.

**Software Requirements:**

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

### 2. Clone repository

```bash
git clone https://github.com/TrieuHzang/baby-sleep-safety-monitor.git
cd baby-sleep-safety-monitor
```

### 3. Lắp đặt phần cứng

1. Cố định Raspberry Pi tại vị trí phù hợp.
2. Kết nối Camera NoIR V2 với cổng CSI.
3. Kết nối USB Microphone.
4. Kết nối USB Speaker.
5. Kết nối module SIM7600CE thông qua USB.
6. Cấp nguồn độc lập cho LED hồng ngoại.
7. Điều chỉnh góc quan sát của camera.
8. Kiểm tra vị trí thu nhận âm thanh.
9. Kiểm tra nguồn cấp và các kết nối phần cứng.

### 4. Kiểm tra thiết bị ngoại vi

**Kiểm tra các thiết bị USB:**

```bash
lsusb
```

**Kiểm tra thiết bị thu âm:**

```bash
arecord -l
```

**Kiểm tra thiết bị phát âm thanh:**

```bash
aplay -l
```

**Kiểm tra các cổng Serial của module SIM7600CE:**

```bash
ls /dev/ttyUSB*
```

### 5. Cấu hình hệ thống

Thiết lập các thông tin tương ứng với môi trường triển khai:

- Đường dẫn các mô hình AI.
- Thiết bị thu nhận hình ảnh.
- Thiết bị thu âm ALSA.
- Thiết bị phát âm thanh.
- Telegram Bot Token.
- Telegram Chat ID.
- Số điện thoại nhận cảnh báo SMS.
- Cổng Serial của module SIM7600CE.
- Các tham số nhận diện và điều phối cảnh báo.

**Lưu ý:** Không đưa Bot Token, Chat ID, số điện thoại hoặc các thông tin xác thực cá nhân lên repository công khai.

### 6. Khởi động hệ thống

Hệ thống được khởi động thủ công trên Raspberry Pi thông qua chương trình Runtime tương ứng với phiên bản triển khai.

Sau khi khởi động, theo dõi thông tin trên Terminal để kiểm tra:

- Trạng thái camera.
- Trạng thái microphone.
- Trạng thái các mô hình AI.
- Trạng thái nhận diện tư thế.
- Trạng thái che phủ vùng mặt.
- Trạng thái nhận diện tiếng khóc.
- Trạng thái cảnh báo.
- Trạng thái phát âm thanh.

Các đường dẫn, cấu hình và lệnh khởi chạy cần được điều chỉnh phù hợp với phiên bản triển khai thực tế.

---

## IX. KIỂM THỬ VÀ ĐÁNH GIÁ

### 1. Kiểm thử chức năng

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
| 9 | Giám sát trong điều kiện thiếu sáng | Kiểm tra camera và LED hồng ngoại |
| 10 | Gửi thông báo Telegram | Kiểm tra kênh cảnh báo chính |
| 11 | Xác nhận cảnh báo | Kiểm tra cơ chế ACK |
| 12 | Kích hoạt cảnh báo dự phòng | Kiểm tra chức năng gửi SMS |
| 13 | Kích hoạt White Noise | Kiểm tra chức năng phát âm thanh |
| 14 | Ghi nhận sự kiện | Kiểm tra lưu trữ SQLite |
| 15 | Tích hợp toàn hệ thống | Kiểm tra sự phối hợp giữa các thành phần |

### 2. Đánh giá mô hình AI

Các mô hình được đánh giá dựa trên các tiêu chí phù hợp với từng bài toán:

- **Accuracy:** Độ chính xác tổng thể.
- **Precision:** Độ chính xác của các dự đoán thuộc lớp quan tâm.
- **Recall:** Khả năng phát hiện các mẫu thực sự thuộc lớp quan tâm.
- **F1-score:** Trung bình điều hòa của Precision và Recall.
- **Confusion Matrix:** Ma trận thể hiện kết quả phân loại.
- **Inference Time:** Thời gian thực hiện suy luận.

Bên cạnh hiệu quả nhận diện, quá trình đánh giá còn xem xét khả năng triển khai và đáp ứng của mô hình trên nền tảng Raspberry Pi 4.

### 3. Đánh giá hệ thống tích hợp

Hệ thống được kiểm thử trên phần cứng thực tế nhằm đánh giá:

- Khả năng thu nhận và xử lý dữ liệu.
- Khả năng thực thi mô hình AI trên thiết bị nhúng.
- Tính ổn định của cơ chế xác nhận trạng thái.
- Khả năng phối hợp giữa các nhánh xử lý.
- Khả năng gửi và xác nhận cảnh báo.
- Khả năng điều phối cảnh báo dự phòng.
- Khả năng ghi nhận thông tin sự kiện.

Ngoài các kịch bản kiểm thử chức năng, hệ thống cũng được thử nghiệm với trẻ trong môi trường thực tế thuộc phạm vi nghiên cứu của đề tài.

---

## X. KẾT QUẢ ĐẠT ĐƯỢC

- [x] Xây dựng nguyên mẫu hệ thống trên Raspberry Pi 4.
- [x] Tích hợp camera và các thiết bị ngoại vi.
- [x] Triển khai mô hình AI trực tiếp trên thiết bị nhúng.
- [x] Phát hiện và xác nhận đối tượng trẻ.
- [x] Trích xuất ROI chứa trẻ.
- [x] Trích xuất các điểm đặc trưng cơ thể bằng RTMPose-m.
- [x] Nhận diện tư thế ngủ.
- [x] Xác định Head ROI.
- [x] Phát hiện che phủ vùng mặt.
- [x] Nhận diện tiếng khóc.
- [x] Xây dựng cơ chế xác nhận trạng thái theo thời gian.
- [x] Xây dựng cơ chế Baby Gate và Unknown Policy.
- [x] Hỗ trợ giám sát trong điều kiện thiếu sáng.
- [x] Gửi cảnh báo qua Telegram.
- [x] Xây dựng cơ chế xác nhận cảnh báo ACK.
- [x] Tích hợp SMS dự phòng qua SIM7600CE.
- [x] Tích hợp chức năng phát White Noise.
- [x] Lưu trữ sự kiện bằng SQLite.
- [x] Tích hợp và kiểm thử toàn hệ thống.
- [x] Thử nghiệm hệ thống trong môi trường thực tế.

<p align="center">
    <img src="docs/images/san_pham.png" width="850">
</p>

<p align="center">
    <i>Sản phẩm sau quá trình thiết kế, triển khai và tích hợp</i>
</p>

---

## XI. HẠN CHẾ

Mặc dù đã hoàn thiện nguyên mẫu tích hợp, hệ thống vẫn còn một số hạn chế:

- Hiệu quả nhận diện phụ thuộc vào góc đặt camera, điều kiện chiếu sáng và mức độ che khuất của đối tượng.
- Dữ liệu huấn luyện và kiểm thử chưa bao phủ toàn bộ các tình huống có thể xuất hiện trong thực tế.
- Tài nguyên tính toán trên Raspberry Pi 4 còn giới hạn.
- Chất lượng thu nhận âm thanh có thể bị ảnh hưởng bởi tiếng ồn môi trường.
- Khả năng gửi cảnh báo từ xa phụ thuộc vào trạng thái kết nối của các kênh truyền thông.
- Cần tiếp tục đánh giá độ ổn định trong quá trình vận hành dài hạn.
- Quá trình khởi động hệ thống hiện được thực hiện thủ công.

---

## XII. HƯỚNG PHÁT TRIỂN

- [ ] Mở rộng bộ dữ liệu huấn luyện và kiểm thử trong nhiều điều kiện thực tế.
- [ ] Nâng cao độ chính xác và tính ổn định của các mô hình AI.
- [ ] Tối ưu thời gian suy luận và mức sử dụng tài nguyên trên thiết bị nhúng.
- [ ] Nghiên cứu các kỹ thuật lượng tử hóa và tối ưu mô hình.
- [ ] Mở rộng phạm vi nhận diện các tình huống tiềm ẩn nguy cơ.
- [ ] Tự động hóa quá trình khởi động hệ thống.
- [ ] Xây dựng cơ chế tự động phục hồi khi xảy ra lỗi.
- [ ] Nâng cao khả năng giám sát và chẩn đoán trạng thái thiết bị.
- [ ] Cải tiến thiết kế cơ khí và bố trí phần cứng.
- [ ] Xây dựng giao diện quản lý và theo dõi lịch sử giám sát.
- [ ] Mở rộng đánh giá trong quá trình vận hành dài hạn.

---

## TÀI LIỆU KỸ THUẬT

| Tài liệu | Nội dung |
| --- | --- |
| [Datasets and Models](docs/DATASETS_AND_MODELS.md) | Thông tin về bộ dữ liệu và các mô hình AI |

## TÀI LIỆU THAM KHẢO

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

---

## BẢO MẬT VÀ QUYỀN RIÊNG TƯ

Các thông tin cá nhân, thông tin xác thực, dữ liệu hình ảnh riêng tư và dữ liệu giám sát nhạy cảm không được công khai trong repository.

Dữ liệu hình ảnh và âm thanh được xử lý trực tiếp trên thiết bị. Việc truyền thông tin ra bên ngoài được thực hiện phục vụ các chức năng cảnh báo đã được cấu hình.

---

## DISCLAIMER

Hệ thống được phát triển phục vụ mục đích nghiên cứu và thực hiện đồ án tốt nghiệp.

Đây là nguyên mẫu nghiên cứu, không phải thiết bị y tế đã được chứng nhận. Hệ thống không thay thế việc giám sát trực tiếp của người chăm sóc, không trực tiếp theo dõi các chỉ số sinh tồn và không đảm bảo phát hiện được tất cả các tình huống nguy hiểm.

---

## AUTHOR

**Trieu Ha Giang**

- Academy of Cryptography Techniques
- Embedded Systems Development
- Embedded Software | Embedded Linux | Edge AI
- Graduation Thesis Project — 2026

[![GitHub](https://img.shields.io/badge/GitHub-TrieuHzang-181717?logo=github&logoColor=white)](https://github.com/TrieuHzang)

---

<p align="center">
    <b>Thank you for visiting this repository!</b>
</p>

<p align="center">
    If you find this project interesting, please consider giving it a ⭐.
</p>
