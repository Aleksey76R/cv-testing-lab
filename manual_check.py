"""Ручной прогон всех тестовых изображений через YOLO."""
from ultralytics import YOLO
from pathlib import Path

model = YOLO("yolov8n.pt")
test_dir = Path("test_images")
output_dir = Path("test_results")
output_dir.mkdir(exist_ok=True)

results_summary = []

for img_path in sorted(test_dir.iterdir()):
    print(f"\n{'='*50}")
    print(f"Проверяю: {img_path.name} ({img_path.stat().st_size} байт)")

    try:
        results = model(str(img_path))
        r = results[0]

        num_boxes = len(r.boxes) if r.boxes is not None else 0
        speed = r.speed

        print(f"  OK! Найдено объектов: {num_boxes}")
        print(f"  Скорость: pre={speed['preprocess']:.1f}ms, "
              f"inference={speed['inference']:.1f}ms, "
              f"post={speed['postprocess']:.1f}ms")

        if num_boxes > 0:
            r.save(str(output_dir / f"result_{img_path.name}"))

        results_summary.append({
            'file': img_path.name,
            'status': 'OK',
            'boxes': num_boxes,
            'speed_ms': speed['inference']
        })

    except Exception as e:
        print(f"  ОШИБКА: {type(e).__name__}: {e}")
        results_summary.append({
            'file': img_path.name,
            'status': 'ERROR',
            'error': str(e)
        })

print(f"\n{'='*50}")
print("ИТОГОВАЯ ТАБЛИЦА:")
print(f"{'Файл':<15} {'Статус':<8} {'Боксы':<8} {'Примечание'}")
print("-" * 50)
for item in results_summary:
    note = item.get('error', f"{item.get('boxes', '?')} объектов")
    boxes_str = str(item.get('boxes', '-'))
    print(f"{item['file']:<15} {item['status']:<8} {boxes_str:<8} {note}")
