# Agent cờ tàn KQKR / KQKQ — bản chạy trên Vercel

Cấu trúc:
```
index.html            giao diện (trang tĩnh)
api/index.py          hàm serverless Python: /api/state, /api/agent_move, /api/analyze, /api/tablebase, /api/judge, /api/random, /api/info
lib/agent.py          agent (mã hóa thế cờ + alpha-beta + mô hình ONNX)
lib/server.py         logic các API (dùng chung với bản chạy trên máy)
v6.onnx               mô hình — TỰ THÊM VÀO THƯ MỤC GỐC
vercel.json           cấu hình hàm + chuyển hướng /api/*
requirements.txt      chess, numpy, onnxruntime
```
