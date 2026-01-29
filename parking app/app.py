import os
import io
import uuid
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, send_file
from ultralytics import YOLO
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

model = YOLO('yolov8n.pt')

TARGET_WIDTH = 1920 
TARGET_HEIGHT = 1080 

PARKING_ZONES = [
    [(0, 688), (167, 560), (322, 561), (26, 846)],
    [(55, 847), (338, 559), (497, 562), (298, 848)],
    [(327, 848), (516, 562), (695, 562), (571, 846)],
    [(597, 848), (710, 561), (870, 561), (825, 846)],
    [(849, 847), (887, 559), (1066, 561), (1106, 847)],
    [(1131, 846), (1082, 560), (1239, 560), (1353, 847)],
    [(1378, 848), (1258, 561), (1413, 560), (1596, 847)],
    [(1622, 848), (1430, 559), (1594, 559), (1856, 848)],
    [(1883, 848), (1618, 563), (1754, 561), (1921, 696)],
    [(187, 547), (365, 403), (481, 399), (335, 548)],
    [(355, 549), (491, 401), (609, 400), (511, 548)],
    [(534, 544), (626, 400), (761, 401), (698, 550)],
    [(719, 548), (774, 402), (894, 401), (874, 548)],
    [(889, 548), (907, 402), (1038, 400), (1063, 547)],
    [(1079, 545), (1051, 401), (1178, 402), (1233, 549)],
    [(1252, 547), (1191, 405), (1320, 402), (1403, 546)],
    [(1422, 546), (1336, 402), (1459, 402), (1592, 545)],
    [(1609, 545), (1476, 404), (1558, 401), (1728, 539)],
    [(472, 311), (539, 263), (624, 260), (574, 310)],
    [(586, 311), (635, 261), (719, 259), (683, 311)],
    [(694, 312), (727, 260), (814, 259), (791, 312)],
    [(799, 313), (823, 261), (906, 260), (896, 310)],
    [(907, 312), (915, 262), (999, 260), (1005, 311)],
    [(1015, 312), (1008, 261), (1090, 261), (1111, 309)],
    [(1121, 311), (1099, 262), (1182, 260), (1219, 309)],
    [(1228, 310), (1190, 260), (1272, 259), (1324, 308)],
    [(1333, 309), (1281, 260), (1361, 258), (1432, 311)],
    [(547, 256), (590, 224), (667, 223), (631, 255)],
    [(644, 256), (674, 226), (745, 223), (724, 254)],
    [(732, 256), (754, 223), (830, 220), (817, 254)],
    [(823, 254), (838, 223), (913, 222), (908, 256)],
    [(917, 256), (920, 223), (994, 222), (998, 256)],
    [(1006, 256), (1000, 224), (1073, 221), (1088, 257)],
    [(1097, 255), (1081, 223), (1154, 222), (1182, 257)],
    [(1190, 257), (1162, 224), (1234, 223), (1270, 256)],
    [(1278, 256), (1242, 224), (1314, 223), (1355, 254)],
    [(630, 191), (666, 167), (723, 166), (701, 190)],
    [(709, 192), (734, 166), (790, 166), (771, 191)],
    [(782, 193), (798, 167), (855, 167), (844, 191)],
    [(852, 192), (862, 167), (919, 165), (916, 188)],
    [(922, 190), (928, 166), (985, 165), (987, 191)],
    [(998, 191), (992, 167), (1048, 167), (1058, 190)],
    [(1065, 190), (1056, 167), (1112, 166), (1131, 190)],
    [(1139, 190), (1119, 168), (1175, 165), (1202, 191)],
    [(1210, 191), (1183, 166), (1236, 165), (1275, 193)],
    [(674, 162), (694, 147), (748, 147), (730, 163)],
    [(741, 160), (754, 147), (805, 145), (794, 162)],
    [(803, 161), (815, 146), (863, 146), (857, 161)],
    [(865, 161), (870, 146), (923, 145), (920, 160)],
    [(927, 161), (928, 147), (981, 145), (983, 161)],
    [(990, 161), (988, 146), (1039, 145), (1047, 162)],
    [(1054, 162), (1046, 147), (1096, 145), (1108, 162)],
    [(1117, 162), (1104, 146), (1156, 146), (1171, 161)],
    [(1180, 162), (1164, 147), (1209, 145), (1233, 160)],
]

last_results = {
    "occupied": 0,
    "free": len(PARKING_ZONES),
    "percent": 0.0,
    "total": len(PARKING_ZONES)
}

def is_car_in_zone(car_box, zone):
    cx = (car_box[0] + car_box[2]) / 2
    cy = car_box[3]
    return cv2.pointPolygonTest(np.array(zone, np.int32), (cx, cy), False) >= 0

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    global last_results
    file = request.files.get('image')
    if not file: return "Файл не выбран", 400

    filename = str(uuid.uuid4()) + ".jpg"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    img_raw = cv2.imread(filepath)
    img = cv2.resize(img_raw, (TARGET_WIDTH, TARGET_HEIGHT))

    results = model.predict(img, classes=[2, 3, 5, 7], conf=0.2)
    car_boxes = results[0].boxes.xyxy.cpu().numpy()

    occupied_count = 0
    statuses = []

    for zone in PARKING_ZONES:
        occupied = False
        for box in car_boxes:
            if is_car_in_zone(box, zone):
                occupied = True
                break
        statuses.append(occupied)
        if occupied: occupied_count += 1

    for i, zone in enumerate(PARKING_ZONES):
        color = (0, 0, 255) if statuses[i] else (0, 255, 0)
        cv2.polylines(img, [np.array(zone, np.int32)], True, color, 2)

    res_filename = "res_" + filename
    cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], res_filename), img)

    total = len(PARKING_ZONES)
    
    last_results = {
        "occupied": occupied_count,
        "free": total - occupied_count,
        "percent": round((occupied_count / total) * 100, 1),
        "total": total
    }

    result_data = {
        **last_results,
        "image": res_filename
    }

    return render_template('index.html', result=result_data)

@app.route('/report')
def report():
    global last_results
    buffer = io.BytesIO()

    p = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    try:
        pdfmetrics.registerFont(TTFont('Arial', '/Library/Fonts/Microsoft/Arial.ttf'))
    except:
        try:
         pdfmetrics.registerFont(TTFont('Arial', '/System/Library/Fonts/Supplemental/Arial.ttf'))
        except:
            try:
                pdfmetrics.registerFont(TTFont('Arial', 'C:/Windows/Fonts/arial.ttf'))
            except:
                print("Шрифт Arial не найден.")

    p.setFont('Arial', 18)
    p.drawCentredString(width / 2, height - 50, "ОТЧЕТ СИСТЕМЫ PARKING AI")
    p.setLineWidth(1)
    p.line(50, height - 65, width - 50, height - 65)

    p.setFont('Arial', 11)
    now = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    y = height - 85
    p.drawString(70, y, f"Дата и время анализа: {now}")

    y -= 18
    p.drawString(70, y, "Система: YOLOv8 Object Detection")
    
    y -= 12
    p.setDash()
    p.setLineWidth(0.5)
    p.line(70, y, width - 70, y)

    y -= 30
    p.setFont('Arial', 13)
    p.drawString(70, y, "Статистика загруженности парковочного пространства:")
    
    p.setFont('Arial', 11)
    y -= 22
    p.drawString(90, y, f"Всего парковочных мест: {last_results['total']}")
    y -= 18
    p.drawString(90, y, f"Занято мест: {last_results['occupied']}")
    y -= 18
    p.drawString(90, y, f"Свободно мест: {last_results['free']}")
    y -= 18
    p.drawString(90, y, f"Процент загруженности: {last_results['percent']}%")

    p.showPage()
    p.save()

    buffer.seek(0)
    return send_file(
        buffer,
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f'parking_report_{datetime.now().strftime("%Y%m%d_%H%M")}.pdf'
    )

if __name__ == '__main__':
    app.run(debug=True, port=8080)
