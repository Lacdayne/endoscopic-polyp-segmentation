# Hướng dẫn sử dụng và duy trì repository

Repository đã được công bố tại [Lacdayne/endoscopic-polyp-segmentation](https://github.com/Lacdayne/endoscopic-polyp-segmentation). Cả hai nhánh ảnh/video, 10 CSV thực nghiệm và các minh chứng nghiên cứu được giữ nguyên. Không cần tạo repository mới hoặc training lại.

## 1. Lấy mã nguồn

```powershell
git clone https://github.com/Lacdayne/endoscopic-polyp-segmentation.git
cd endoscopic-polyp-segmentation
python tools/check_integrity.py
```

## 2. Chuẩn bị trọng số gốc

Nếu còn 6 ZIP gốc, dùng đường dẫn thư mục chứa ZIP:

```powershell
python tools/prepare_release_assets.py --archives "E:/THU_MUC_CHUA_ZIP" --mode install --key-only
```

Hoặc lấy từ 2 thư mục gốc:

```powershell
python tools/prepare_release_assets.py --local-image "E:/U-2-Net" --local-video "E:/Polyp-seg" --mode install --key-only
```

Bỏ `--key-only` nếu muốn cài tất cả 13 checkpoint. Công cụ kiểm tra SHA-256 và không ghi đè file khác nội dung.

## 3. Chạy ứng dụng

Cài dependencies theo [installation guide](docs/installation.md). Tại thư mục gốc repository:

```powershell
python image_segmentation/serve.py
python video_segmentation/src/serve.py
```

Mở http://127.0.0.1:5001 cho ảnh và http://127.0.0.1:5000 cho video (chạy hai terminal riêng). Hướng dẫn chọn temporal inference có trong tài liệu cài đặt. Các launcher mới vẫn cần kiểm thử Flask end-to-end trên môi trường có đầy đủ dependencies.

## 4. Demo và checkpoint

Các ảnh demo và GIF gốc đã được trình bày tại [gallery](assets/demo/README.md). Chỉ bản sao trình bày được che metadata và thay đổi kích thước; dữ liệu, model và kết quả nghiên cứu gốc không bị sửa.

Checkpoint nhị phân chưa có trên GitHub Releases. Để chuẩn bị file release từ ZIP:

```powershell
python tools/prepare_release_assets.py --archives "E:/THU_MUC_CHUA_ZIP" --mode release
```

Thư mục `release_assets/` bị loại khỏi Git thông thường. Chỉ đính kèm trọng số vào Release khi có quyền phân phối, sau đó cập nhật URL thực tế trong `weights/model_registry.csv`. Không đưa dataset, file bệnh nhân hoặc secrets lên Git.

Xem [validation](docs/validation.md) để biết các kiểm thử đã thực hiện và giới hạn hiện tại.
