# Giai đoạn 3: Thiết kế thí nghiệm

- Đặt câu hỏi trước, rồi mới chọn thí nghiệm. Mỗi ablation chỉ đổi một yếu tố.
- Luôn có sàn so sánh: persistence `û(t+Δ) = u(t)`.
- Ít nhất 3 seed; ghi rõ seed thay đổi cái gì.
- Sai số dữ liệu phải nhỏ hơn nhiều so với sai số mô hình.
- Baseline được tinh chỉnh công bằng.
- So tốc độ: cùng phần cứng, cùng số luồng, cùng mức sai số. So với bộ giải mịn hơn mức cần
  thiết sẽ thổi phồng lợi thế của mạng.
- Tính cả chi phí sinh dữ liệu và train: cần bao nhiêu lần suy luận thì mới hòa vốn?
