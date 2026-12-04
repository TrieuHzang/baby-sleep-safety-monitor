
# Cấu hình tự khởi chạy Real Baby R46I

## 1. Giới thiệu

Thư mục này chứa cấu hình systemd để quản lý chương trình giám sát an toàn giấc ngủ trẻ sơ sinh trên Raspberry Pi 4.

Chương trình Real Baby R46I hỗ trợ giám sát liên tục, xử lý sự kiện không giới hạn tổng số lần theo phiên và quản lý vòng đời tiến trình thông qua systemd.

## 2. Thành phần

- `baby-real-r46i.service`: cấu hình dịch vụ systemd.
- `run_live.py`: chương trình khởi chạy và quản lý tiến trình.
- `r46i_unlimited_boot.py`: bộ điều chỉnh giới hạn sự kiện.
- `r46l_real_live_candidate.py`: chương trình tích hợp suy luận thị giác.
- `selftest_r46i_unlimited_integration.py`: kiểm thử tích hợp ngoại tuyến.

Thư mục triển khai chương trình trên Raspberry Pi:

`/home/pi4/step260r46i_candidate`

Môi trường Python xử lý AI:

`/home/pi4/baby_monitor_venvs/vision/bin/python`

## 3. Cấu hình vận hành

| Tham số | Chức năng |
|---|---|
| `--seconds 0` | Giám sát không giới hạn thời gian |
| `--max-events 0` | Không giới hạn tổng số sự kiện trong phiên |
| `--real` | Sử dụng các kênh cảnh báo thật |
| `--speaker-real` | Cho phép phát âm thanh qua loa |
| `--volume-checked` | Xác nhận âm lượng đã được kiểm tra |

Cấu hình systemd:

| Thuộc tính | Giá trị |
|---|---|
| Restart | on-failure |
| RestartSec | 30s |
| StartLimitIntervalSec | 600s |
| StartLimitBurst | 3 |
| KillSignal | SIGINT |
| KillMode | mixed |
| TimeoutStopSec | 90s |

Việc loại bỏ giới hạn tổng số sự kiện không loại bỏ các cơ chế xác nhận ACK, chống trùng hoặc chính sách điều phối cảnh báo.

## 4. Cài đặt dịch vụ

Chỉ cài đặt sau khi đã triển khai đầy đủ các mô hình AI, thư viện và module phụ thuộc trên Raspberry Pi.

Sao chép file dịch vụ:

```bash
sudo install -m 0644 \
  /home/pi4/step260r46i_candidate/baby-real-r46i.service \
  /etc/systemd/system/baby-real-r46i.service
```

Nạp lại cấu hình:

```bash
sudo systemctl daemon-reload
```

Kiểm tra dịch vụ:

```bash
systemctl cat baby-real-r46i.service
systemctl is-enabled baby-real-r46i.service
```

## 5. Kích hoạt và quản lý

Chỉ kích hoạt khi không có chương trình khác đang sử dụng camera hoặc microphone, và khi đã xác minh các kênh cảnh báo thật.

Kích hoạt tự khởi chạy:

```bash
sudo systemctl enable --now baby-real-r46i.service
```

Kiểm tra trạng thái:

```bash
systemctl status baby-real-r46i.service
```

Xem nhật ký:

```bash
journalctl -u baby-real-r46i.service -f
```

Dừng dịch vụ:

```bash
sudo systemctl stop baby-real-r46i.service
```

Tắt tự khởi chạy:

```bash
sudo systemctl disable --now baby-real-r46i.service
```

Không vận hành đồng thời hai chương trình giám sát sử dụng chung camera hoặc microphone.

## 6. Kết quả kiểm thử

Đã hoàn thành các kiểm thử ngoại tuyến:

- Tiếp nhận thành công 15 sự kiện bằng `LifecycleCoordinator`.
- Sự kiện thứ 11 đến 15 không bị chặn bởi giới hạn tổng số sự kiện.
- SQLite ghi nhận đủ 15 tuyến cảnh báo.
- Cơ chế chống trùng `event_id` hoạt động đúng.
- Bộ vận chuyển giả lập thực hiện đủ 15 lượt gửi Telegram.
- ACK ngăn gửi SMS trong bài kiểm thử.
- Kiểm thử tích hợp dưới systemd-run thành công.
- Truyền mã thoát từ chương trình con về launcher chính xác.
- Launcher chuyển tiếp SIGINT và cho phép chương trình con dừng an toàn.
- systemd gửi SIGINT khi thực hiện dừng dịch vụ thử nghiệm.
- Kiểm tra cú pháp file dịch vụ bằng systemd-analyze verify.

Các bài kiểm thử không sử dụng camera, microphone hoặc gửi cảnh báo thật.

## 7. Giới hạn và hướng hoàn thiện

Cơ chế điều phối sự kiện không giới hạn tổng số lần theo phiên đã vượt qua kiểm thử tích hợp ngoại tuyến.

Dịch vụ Real Baby chưa được kích hoạt tự khởi chạy trên Raspberry Pi và chưa được kiểm thử vận hành dài hạn với toàn bộ phần cứng và kênh cảnh báo thật.

Các nội dung cần đánh giá thêm bao gồm khả năng phục hồi sau lỗi phần cứng, quản lý dung lượng nhật ký, trạng thái cảnh báo sau khi khởi động lại và tính ổn định khi hoạt động liên tục.

Hệ thống là nguyên mẫu nghiên cứu, không thay thế sự giám sát trực tiếp của người chăm sóc.
