# Team - Lab 19

## Nhóm và đóng góp cá nhân

- **Nhóm:** NguyenHoangViet, lớp L3A
- **Thành viên:** Nguyễn Hoàng Việt (2A202603487)
- **Phụ trách:** thiết kế Grid Navigation Environment, deterministic Verifier, dataset pipeline, kiểm thử red-team và submission documentation.

`submission/trajectory_lab.py` tạo task theo seed và đánh giá trajectory độc lập. `submission/model_policy.py` kết nối Gemini Free Tier/Ollama, gửi actor-visible observations, giới hạn request và lưu response, actions, latency/token usage, verdict, reward cùng lỗi runtime. Tôi rà soát và replay các nhãn bằng verifier; không chỉnh verifier để tăng acceptance.

**AI assistance:** OpenAI Codex hỗ trợ đọc yêu cầu, triển khai adapter/reporting, viết test và rà soát evidence. Tôi chịu trách nhiệm kiểm tra code, chạy tests, xác minh số liệu và quyết định nội dung nộp.

## Evidence cuối

- Simulator: 40 tasks × 8 = 320 runs; 122 PASS, 198 FAIL (14 `goal_not_reached`, 184 `inefficient_trajectory`), acceptance 38.125%. Hai baseline files có SHA-256 `069ee9748b464abf0b76f2c854f171d34e58c8ac9af68f2bdef509a0095c1ec7`.
- Gemini smoke: 2 completed, 1 accepted / 1 rejected (`out_of_bounds`), 22 requests.
- Gemini V1 retry: 5 completed policy failures (3 `goal_not_reached`, 2 `out_of_bounds`), 1 budget-truncated partial. Acceptance trên completed rollouts 0/5. Lần chạy V1 trước đó dừng sau HTTP 503; partial provider failure được lưu riêng và không tính vào completed acceptance.
- Có thêm 2 HTTP 400 attempts trong historical artifacts. Tổng measured requests: 132/240. Policy V2 chưa triển khai/chạy và được ghi là future work.
- Final audit replay: 649 trajectory records khớp verifier. Regression suite: 21 tests PASS.

## Reproducibility và giới hạn

Trong `submission/`, chạy `python -m unittest discover -s tests -v`; simulator tái sinh bằng `python trajectory_lab.py --tasks 40 --attempts 8 --output data/simulator_trajectories.json`. Live model output không deterministic; các JSON đã lưu là evidence cho đúng lần chạy. Key bị lộ đã được xoay; không lưu credential trong repository. Rubric được đối chiếu tại `RUBRIC.md`; PDF bài giảng không có trong workspace. Chi tiết checksum, request accounting và trạng thái dừng ở `submission/data/experiment_checkpoint.json`.
