import cv2
import numpy as np
from pathlib import Path

Path("test_images").mkdir(exist_ok=True)

img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
cv2.imwrite("test_images/normal.jpg", img)

black = np.zeros((640, 640, 3), dtype=np.uint8)
cv2.imwrite("test_images/blak.jpg", black)

big = np.random.randint(0, 255, (2160, 3840, 3), dtype=np.uint8)
cv2.imwrite("test_image/4k.jpg", big)

tiny = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
cv2.imwrite("test_image/tiny.jpg", tiny)

Path("test_images/empty.jpg").touch()

with open("test_images/fake.jpg", "w") as f:
	f.write("Это не картинка, а текст!")

print("Создано 6 текстовых изображений в test_images/")
