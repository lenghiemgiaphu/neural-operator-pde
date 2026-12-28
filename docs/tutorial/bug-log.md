# Nhật ký lỗi

| Triệu chứng | Cách tìm ra | Nguyên nhân | Sửa |
|---|---|---|---|
| Dữ liệu OOD ν=0.02 sai khác 6e-3 | So nghiệm n=512 với n=1024 | Lưới không đủ cho lớp chuyển tiếp mỏng | n_fine=1024, dt=1e-3 |
| Git có thể bỏ qua `src/nopde/data/` | Rà `.gitignore` | Mẫu `data/` khớp mọi cấp thư mục | Dùng `/data/` |
| Train có thể dùng dữ liệu cũ | Rà luồng đọc dữ liệu | `train` không đọc `meta.json` | `check_dataset` và test |
