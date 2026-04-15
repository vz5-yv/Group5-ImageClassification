# 1. Sử dụng base image là Python
FROM python:3.11-slim

# Thiết lập thư mục làm việc trong container
WORKDIR /app

# 2. Cài đặt thư viện cần thiết qua file requirements.txt
COPY requirements.txt .
# Nâng cấp pip và cài đặt không lưu cache để tối ưu dung lượng ảnh
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 3. Copy file mô hình (.pkl) và file cấu trúc/server giao tiếp dự đoán
# Chú ý: Cần copy cả model.py vì MyCNN được refer tới khi pickle.load() chạy.
COPY image_model.pkl .
COPY model.py .
COPY server.py .

# 4. Mở cổng kết nối 8888
EXPOSE 8888

# 5. Lệnh chạy server như yêu cầu:
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8888"]
