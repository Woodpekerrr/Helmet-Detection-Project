from ultralytics import YOLO

#โหลดโมเดzล
model = YOLO("C:/Users/Pootawan/PycharmProjects/yolov11/runs/train/train73/weights/best.pt")

#ทดสอบและบันทึกผลลัพธ์ในโฟลเดอร์ที่ระบุ
results = model.predict(
    source="C:/Users/Pootawan/PycharmProjects/yolov11/testpicture/image",
    conf=0.7,
    save=True,
    save_txt=True,  # บันทึกผลลัพธ์เป็นข้อความ (เพิ่มได้)
    save_dir="C:/Users/Pootawan/PycharmProjects/yolov11/runs/detect"  # โฟลเดอร์เป้าหมาย
)

#แจ้งผล
print("ผลลัพธ์ถูกบันทึกลงในโฟลเดอร์ 'yolov11/runs/detect' แล้ว")