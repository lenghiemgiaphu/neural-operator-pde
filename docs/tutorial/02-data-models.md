# Giai đoạn 2: Dữ liệu và mô hình

## Bài toán học
`G: (u(t), ν, Δ) → u(t+Δ)`. Vì PDE autonomous, mọi cặp `(u(s), u(s+lag))` đều là mẫu hợp lệ.

## Dữ liệu đa độ phân giải
Giải trên lưới mịn rồi lấy điểm thưa. Hệ số ngẫu nhiên của điều kiện đầu không phụ thuộc N,
nên cùng seed cho cùng một hàm liên tục trên mọi lưới.

## FNO
`v_{l+1}(x) = σ( F⁻¹[R_l · F v_l](x) + W_l v_l(x) )`, với `R_l` chỉ tác động lên mode thấp.
- Phần phổ không phụ thuộc lưới khi `norm="forward"`.
- Phi tuyến σ sinh tần số cao, nên FNO đầy đủ chỉ **xấp xỉ** bất biến độ phân giải.
- Nhánh `W_l` (conv 1×1) giữ được tần số cao.

## Baseline
CNN và U-Net dùng padding tuần hoàn, nhưng kernel tính theo số điểm lưới. Đổi độ phân giải là
đổi kích thước vật lý của kernel. Vì vậy phải báo cáo cả cách chạy thẳng (`native`) và cách
chạy ở lưới train rồi nội suy (`resample`).

## Loss
L2 tương đối: `‖û − u‖ / ‖u‖`, lấy trung bình theo mẫu.

## Physics-informed
Residual `P[∂Δ û + N(û) − ν ∂xx û]`, `P` giữ các mode `|m| < N/3`, chia cho độ lớn vế phải PDE tại đầu vào. `∂Δ` lấy bằng autodiff chế độ forward (`torch.func.jvp`).
Vì mỗi đầu ra chỉ phụ thuộc Δ của chính nó, một lần jvp với tiếp tuyến toàn 1 cho đủ đạo hàm.
Δ được lấy ngẫu nhiên nên không cần nhãn. Đạo hàm không gian tính bằng phổ, nên lưới quá thô
làm residual sai dù mô hình đúng.

## Lỗi thường gặp
Đếm trọng số phức là một tham số; BatchNorm trộn các mẫu; quá nhiều mode so với lưới;
dùng tập test để chọn mô hình.
