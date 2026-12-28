# Đáp án

1. K = 21, vì cần 3K < 64.
2. Với Taylor-Green, `u·∇ω = 0`, nên dấu của nó không ảnh hưởng.
3. `ψ = cos x + (cos 2y)/4`, `u = −(sin 2y)/2`, `v = sin x`. Suy ra
   `u·∇ω = −1.5 sin x sin 2y`.
4. 32 × 32 × 16 × 2 = 32 768.
5. GELU sinh tần số vượt quá lưới thô; chúng bị chồng phổ khác nhau ở mỗi lưới.
6. BatchNorm làm đầu ra của một mẫu phụ thuộc mẫu khác, nên jvp theo vector toàn 1 không còn
   là đạo hàm riêng của từng mẫu.
7. Lớp chuyển tiếp mỏng cỡ O(ν) cần nhiều mode; φ trải rộng độ lớn gây mất chữ số.
8. Test đẳng biến tịnh tiến, chỉ khi test đó dựng mô hình với `use_grid=true`; test hiện tại
   dùng mặc định nên cần truyền thêm override.
