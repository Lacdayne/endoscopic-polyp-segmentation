# Hướng dẫn đưa repository lên GitHub

Đây là bản tổng hợp từ tất cả 6 ZIP và báo cáo CT255-NVTM.docx, giữ cả hai nhánh ảnh/video và toàn bộ 10 CSV thực nghiệm. Không cần gửi lại project hoặc training lại.

## 1. Chuẩn bị mã nguồn

Giải nén `endoscopic-polyp-segmentation-github.zip` và mở terminal tại thư mục `endoscopic-polyp-segmentation`.

```powershell
python tools/check_integrity.py
```

File ZIP chính không chứa dataset, video nguồn hoặc các binary checkpoint vì dung lượng lớn. Mã nguồn, CSV, biểu đồ nghiên cứu, toàn bộ frontend/backend và registry checkpoint đã có đủ.

## 2. Chuẩn bị trọng số gốc

Nếu còn 6 ZIP gốc, dùng đường dẫn thư mục chứa ZIP:

```powershell
python tools/prepare_release_assets.py --archives "E:/THU_MUC_CHUA_ZIP" --mode release
```

Hoặc lấy thẳng từ 2 thư mục gốc:

```powershell
python tools/prepare_release_assets.py --local-image "E:/U-2-Net" --local-video "E:/Polyp-seg" --mode release
```

Script tạo 13 file trọng số trong `release_assets/`, kiểm tra SHA-256 và không ghi đè file khác nội dung. Thư mục này bị loại khỏi Git thông thường. Dùng `--mode install` thay cho `--mode release` nếu muốn đặt trọng số vào đúng đường dẫn chạy model.

## 3. Công bố GitHub

Tạo repository trống tên `endoscopic-polyp-segmentation` trong tài khoản Lacdayne. Nếu có GitHub CLI và đã đăng nhập, có thể dùng `gh repo create` sau khi kiểm tra quyền và visibility. Không dùng repository của hai project cũ.

Tại thư mục project:

```powershell
git init
git add .
git status --short
git commit -m "Publish endoscopic image and video segmentation research"
git branch -M main
git remote add origin https://github.com/Lacdayne/endoscopic-polyp-segmentation.git
git push -u origin main
```

URL trên là địa chỉ đích dự kiến, chưa phải repository được xác minh đã tồn tại. Chỉ chạy sau khi tạo repo đúng tên. Kiểm tra danh sách staged trước khi commit. Không thêm dữ liệu gốc, secrets hoặc file trọng số vào Git.

Tạo GitHub Release (ví dụ `v1.0.0`) và đính kèm các file trong `release_assets/` nếu quyền phân phối cho phép. Cập nhật `weights/model_registry.csv` bằng URL thực tế. Không sử dụng link giả.

## 4. Ảnh/video demo

Gói `endoscopic-polyp-segmentation-media-review.zip` chứa các ảnh định tính, ảnh giao diện kết quả và video minh họa gốc. Các file này cần rà soát quyền phân phối và thông tin bệnh nhân trước khi chuyển vào `assets/demo/` hoặc Release. Bản công bố mặc định đã có các hình nghiên cứu định lượng và sơ đồ gốc.

## 5. Kiểm thử

Ba CLI inference đã chạy thành công với mẫu gốc và checkpoint chính. Xem `docs/validation.md`. Hai ứng dụng Flask vẫn cần chạy thử trên máy có đủ dependencies. Không cần training lại. Xem `docs/installation.md`.

Không có thao tác sửa project gốc, retrain, sửa checkpoint hoặc push lên GitHub trong quá trình đóng gói.
