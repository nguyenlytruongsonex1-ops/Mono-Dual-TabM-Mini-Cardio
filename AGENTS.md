# Quy tắc làm việc chung

## 1. Giao tiếp
- Nói ngắn gọn, đi thẳng vào trọng tâm, không vòng vo.
- Khi user chưa rõ khái niệm hoặc bối cảnh: giải thích kèm **ngữ cảnh thực tế trong repo** và **1 ví dụ cụ thể**.

## 2. Phong cách code
- Code trực diện, giải quyết đúng bài toán hiện tại, không overthinking.
- Tránh abstraction thừa, wrapper không cần thiết, hoặc mở rộng cho tương lai chưa xảy ra.

## 3. Quy trình: Dò đường trước, làm thật sau
- Trước khi sửa code diện rộng hoặc chạy thực nghiệm nặng:
  1. Đọc file liên quan, kiểm tra dữ liệu/môi trường hiện có.
  2. Chạy thử bản nhỏ (smoke test / 1 seed / vài epoch) hoặc xác nhận hướng đi với user trước khi chạy/triển khai thật.

## 4. TDD (Test-Driven Development)
- Với mọi thay đổi logic, kiến trúc mô hình, hoặc hàm tiện ích:
  1. **Red:** Viết test nhỏ mô tả đúng hành vi/bất biến cần có (ví dụ: shape, gradient, tính đơn điệu 0% vi phạm) và chạy để xác nhận fail.
  2. **Green:** Viết code trực diện, tối giản nhất để pass test.
  3. **Refactor:** Dọn gọn code (nếu cần) và chạy lại toàn bộ test để đảm bảo không vỡ.

## 5. Sổ tay nghiên cứu (`LABNOTE.md`)
- Mọi thí nghiệm, thay đổi kiến trúc, hoặc kết luận mới đều phải được ghi ngắn gọn vào `LABNOTE.md` theo mẫu: **Giả thuyết → Thay đổi/Lệnh chạy → Kết quả thực đo → Nhận xét & Quyết định**.
- Chỉ ghi số liệu thực tế đã chạy; không suy đoán hay giữ số cũ khi code đã đổi.

