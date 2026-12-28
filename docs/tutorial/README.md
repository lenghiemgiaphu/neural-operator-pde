# Tài liệu học (bản nháp, cần rà soát)

| File | Nội dung |
|---|---|
| `01-math-solvers.md` | Giả phổ, khử răng cưa, IF-RK4, Cole-Hopf, NS dạng xoáy |
| `02-data-models.md` | Toán tử nghiệm, dữ liệu, FNO, baseline, physics loss |
| `03-experiments.md` | Thiết kế thí nghiệm công bằng |
| `exercises.md` / `answers.md` | Bài tập và đáp án |
| `bug-log.md` | Lỗi đã gặp và cách tìm nguyên nhân |

## Thứ tự cài đặt module

Cài từng module, chạy test tương ứng cho đến khi xanh, rồi mới đối chiếu code tham chiếu.

| Bước | Module | Test tự kiểm tra |
|---|---|---|
| 1 | `solvers/spectral.py`, `initial_conditions.py` | `tests/test_spectral.py` |
| 2 | `integrators.py`, `burgers.py`, `cole_hopf.py` | `tests/test_burgers.py` |
| 3 | `navier_stokes.py` | `tests/test_navier_stokes.py` |
| 4 | `spectral_conv.py`, `fno.py`, `baselines.py`, `operator.py` | `tests/test_models.py` |
| 5 | `losses.py` | `tests/test_losses.py` |
| 6 | `data/`, `evaluate.py`, `train.py` | `tests/test_pipeline.py` |
