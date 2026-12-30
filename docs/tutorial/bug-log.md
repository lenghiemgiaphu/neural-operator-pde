# Nhật ký lỗi

| Triệu chứng | Cách tìm ra | Nguyên nhân | Sửa |
|---|---|---|---|
| Dữ liệu OOD ν=0.02 sai khác 6e-3 | So nghiệm n=512 với n=1024 | Lưới không đủ cho lớp chuyển tiếp mỏng | n_fine=1024, dt=1e-3 |
| Git có thể bỏ qua `src/nopde/data/` | Rà `.gitignore` | Mẫu `data/` khớp mọi cấp thư mục | Dùng `/data/` |
| Train có thể dùng dữ liệu cũ | Rà luồng đọc dữ liệu | `train` không đọc `meta.json` | `check_dataset` và test |
| Physics loss của nghiệm **đúng** lên tới 0.68 (ν=0.05, lưới 128) | Đưa nghiệm tham chiếu vào `burgers_residual` | Số hạng phi tuyến bị lọc 2/3 nhưng `u_t` và khuếch tán thì không, nên mode cao không thể cân bằng | Chiếu residual lên dải giữ lại, chuẩn hóa, lưới 256 |
| Sai số có vẻ tăng 75 lần từ lag 1 đến 20 | Tách sai số theo thời điểm bắt đầu | Lag dài chỉ bắt đầu được ở s=0, nơi bài toán khó nhất | `evaluate_lag` trả về sai số theo từng s |
| CNN kém ở Δ lớn dù tinh chỉnh | Lấy gradient của một điểm đầu ra theo đầu vào | Tầm nhìn 1.57 rad, ngắn hơn quãng thông tin truyền đi | Dilation 1, 2, 4, 8 |
| Bộ giải n=256 bị chấm sai số 6.2e-3 thay vì 5e-5 | So hai cách đưa về lưới 64 | Đích lấy điểm thưa, còn nghiệm bộ giải bị cắt phổ | Lấy điểm thưa cho cả hai |
| Test tập OOD vẫn xanh khi dải ν sai | Cấy lỗi vào `SPLITS` | Test đọc lại chính bảng `SPLITS` nên vòng tròn | Ghi kỳ vọng trực tiếp trong test |
| `git: unknown` trong `metrics.json` | Chạy script từ thư mục khác | Lệnh git chạy ở thư mục hiện hành | Chạy git tại thư mục mã nguồn |
| Lượt chạy dừng lúc nạp dữ liệu: không cấp phát được 2.05 GiB | Đọc traceback, đo bộ nhớ lúc nạp | Nhiều lượt cùng nạp trọn tệp train 2 GB; máy không có pagefile nên giới hạn cấp phát bằng RAM | Đọc theo khối (`_read_blocks`), bắt đầu từng lượt một; `test_blockwise_reading_matches_numpy` |
| Năm lượt physics loss dừng giữa chừng: không cấp phát được 1–2 MiB | Đối chiếu giờ lỗi với sự kiện 2004 của Windows | Một chương trình Python khác chiếm 7.5–7.9 GB, hết bộ nhớ có thể cấp phát | `run_on_ac.py --min-free-gb`: chỉ bắt đầu lượt mới khi còn đủ bộ nhớ; chạy tiếp từ checkpoint |
| Sinh tập dịch chuyển NS ν=5e-4 dừng: `solver blew up before snapshot 4` | Chạy riêng từng quỹ đạo với dt 0.01, 0.005, 0.0025 | Trường đầu nhanh nhất có max(abs(u)+abs(v)) = 3.85; trên lưới 256, dt=0.01 vượt giới hạn ổn định của RK4 (3.3 > 2.8) | dt=0.005 cho các điều kiện lưới 256 (lệch 4e-8 so với dt=0.0025); `test_navier_stokes_time_step_is_stable_for_every_initial_field` |
