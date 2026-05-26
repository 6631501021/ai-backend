from ultralytics import YOLO
model = YOLO("readingthai_train.pt")
print(model.names)