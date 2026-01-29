import cv2
import numpy as np
import os

img_path = 'parking.jpeg'

if not os.path.exists(img_path):
    print(f"Файл не найден! Убедитесь, что {img_path} лежит в папке {os.getcwd()}")
    exit()

file_bytes = np.fromfile(img_path, dtype=np.uint8)
img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

if img is None:
    print("Ошибка: Не удалось загрузить изображение.")
    exit()

all_zones = []
current_points = []

def click_event(event, x, y, flags, params):
    global img
    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append((x, y))
        
        cv2.circle(img, (x, y), 3, (0, 255, 0), -1)
        cv2.putText(img, str(len(current_points)), (x+5, y-5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow('Setup', img)

        if len(current_points) == 4:
            all_zones.append(list(current_points))
            
            cv2.polylines(img, [np.array(current_points, np.int32)], True, (255, 0, 0), 2)
            cv2.imshow('Setup', img)
            
            current_points.clear()
            
            print("\n" + "="*30)
            print("PARKING_ZONES = [")
            for zone in all_zones:
                print(f"    {zone},")
            print("]")
            print("="*30)

cv2.imshow('Setup', img)
cv2.setMouseCallback('Setup', click_event)
cv2.waitKey(0)
cv2.destroyAllWindows()