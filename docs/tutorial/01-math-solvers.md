# Giai đoạn 1: Toán và bộ giải

## Ý tưởng
Trên miền tuần hoàn, `u(x) = Σ_k û_k e^{ikx}` và đạo hàm trở thành phép nhân: `∂x → ik`.
Phương pháp giả phổ tính đạo hàm trong không gian Fourier, tính tích trên lưới vật lý.

## Khử răng cưa
Tích của hai mode `|m| ≤ K` sinh mode tới `2K`. Trên lưới N điểm, mode `2K` bị hiểu nhầm
thành `2K − N`. Muốn nó không rơi vào dải giữ lại cần `N − 2K > K`, tức `K < N/3`.

## Burgers
`u_t + (u²/2)_x = ν u_xx`. Trong Fourier: `dû/dt = −νk² û − (ik/2)·F[u²]`.
Dạng bảo toàn giữ nguyên trung bình của u (mode k=0 không đổi).

## IF-RK4
Đặt `w = e^{νk²t} û`. Khi đó `w' = e^{νk²t} N(û)`, số hạng khuếch tán cứng được tích phân
chính xác, chỉ còn phần phi tuyến dùng RK4. Với `E = e^{Lh}`, `E½ = e^{Lh/2}`:

```
k1 = N(v)
k2 = N(E½ (v + h/2 k1))
k3 = N(E½ v + h/2 k2)
k4 = N(E v + h E½ k3)
v' = E v + h/6 (E k1 + 2 E½ (k2 + k3) + k4)
```

## Cole-Hopf
Đặt `u = −2ν φ_x/φ` thì φ thỏa phương trình nhiệt `φ_t = ν φ_xx`, với
`φ(x,0) = exp(−(1/2ν) ∫u0 dx)`. φ tuần hoàn khi `u0` có trung bình bằng 0.
ν nhỏ làm φ trải nhiều bậc độ lớn và sai số làm tròn phá kết quả.

## Navier-Stokes dạng xoáy
`ω_t + u·∇ω = νΔω + f`, `Δψ = −ω`, `u = ψ_y`, `v = −ψ_x`.
Trong Fourier: `ψ̂ = ω̂/|k|²` (đặt mode 0 bằng 0). Vận tốc tự động không phân kỳ.

## Kiểm chứng
- Cole-Hopf: kiểm cả phi tuyến của Burgers.
- Taylor-Green: nghiệm `ω ∝ e^{−2νk²t}`. Đối lưu triệt tiêu, nên **không** kiểm số hạng phi tuyến.
- Nghiệm chế tạo: chọn ω tùy ý, tính forcing tương ứng, so nghiệm số với ω.
- Hội tụ: giảm h một nửa thì sai số giảm khoảng 16 lần; tăng N thì sai số giảm kiểu phổ.

## Lỗi thường gặp
Lẫn trục x/y (`indexing="ij"`); quên lọc trước khi nhân; đạo hàm bậc lẻ ở mode Nyquist;
dt quá lớn làm nổ số; lấy cả điểm cuối của miền tuần hoàn.
