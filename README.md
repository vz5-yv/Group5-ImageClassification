# MỤC LỤC CHI TIẾT (DỰ ÁN PHÂN LOẠI ẢNH VỆ TINH - C# ML.NET)

## LỜI MỞ ĐẦU
---

## CHƯƠNG 1: TỔNG QUAN VỀ ĐỀ TÀI VÀ CÔNG NGHỆ SỬ DỤNG
### 1.1. Giới thiệu bài toán phân tích ảnh vệ tinh
### 1.2. Công nghệ cốt lõi
- **1.2.1. Ngôn ngữ C# và nền tảng .NET 8 SDK**
- **1.2.2. Thư viện ML.NET và công cụ Model Builder**
- **1.2.3. Framework ASP.NET Core Minimal API**
- **1.2.4. Công nghệ Containerization với Docker**

---

## CHƯƠNG 2: XÂY DỰNG VÀ HUẤN LUYỆN MÔ HÌNH AI (AI Engineer)
### 2.1. Chuẩn bị và gán nhãn tập dữ liệu ảnh vệ tinh
### 2.2. Huấn luyện mô hình Image Classification với ML.NET Model Builder
### 2.3. Phân tích các chỉ số đánh giá (Accuracy, Micro-score, Macro-score)
### 2.4. Xuất bản và quản lý file mô hình (`ML.mlnet`)
- **2.4.1. Cấu trúc file ML.consumption.cs và ML.training.cs**
- **2.4.2. Cơ chế lưu trữ Model Persistence trong .NET**

---

## CHƯƠNG 3: PHÁT TRIỂN HỆ THỐNG BACK-END API (Back-end Developer)
### 3.1. Thiết lập Project Web API (.csproj) và quản lý NuGet Packages
### 3.2. Cấu hình PredictionEnginePool trong Program.cs
### 3.3. Xây dựng Endpoint `/predict` xử lý dữ liệu Image Stream
- **3.3.1. Tiếp nhận file qua IFormFile**
- **3.3.2. Chuyển đổi MemoryStream sang ModelInput**
### 3.4. Tích hợp và cấu hình Swagger UI (Swashbuckle) để tài liệu hóa API

---

## CHƯƠNG 4: TRIỂN KHAI VÀ PUBLIC HỆ THỐNG (DevOps Specialist)
### 4.1. Quy trình Dockerization ứng dụng .NET
- **4.1.1. Viết Dockerfile tối ưu cho .NET 8 Runtime**
- **4.1.2. Build và quản lý Docker Image**
### 4.2. Cấu hình CORS và Port Mapping cho môi trường Production
### 4.3. Triển khai truy cập từ xa (Public Link)
- **4.3.1. Sử dụng Cloudflare Tunnel để tạo URL công khai (Public Domain)**
- **4.3.2. Kiểm tra kết nối từ Internet vào Docker Container**

---

## CHƯƠNG 5: GIAO DIỆN NGƯỜI DÙNG VÀ TÍCH HỢP HỆ THỐNG (Full-stack & Client)
### 5.1. Xây dựng giao diện Web tải lên ảnh vệ tinh
- **5.1.1. Logic xử lý Preview ảnh trước khi gửi**
- **5.1.2. Gọi API và xử lý kết quả JSON từ Backend**
### 5.2. Hiển thị kết quả dự đoán và độ tin cậy (Confidence)
### 5.3. Kiểm thử tích hợp toàn diện hệ thống (End-to-End Testing)
### 5.4. Đánh giá hiệu năng và trải nghiệm người dùng

---

## KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
## TÀI LIỆU THAM KHẢO
## PHỤ LỤC
