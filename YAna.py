import torch
import random
import time
import cv2
import pandas as pd
import numpy as np
from diffusers import StableDiffusionPipeline
from threading import Thread

# Загрузка модели
model_name = "stabilityai/stable-diffusion-2-1"
pipe = StableDiffusionPipeline.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    revision="fp16"
).to("cuda")

# Загрузка данных
df = pd.read_csv("poems.csv")
df = df.dropna()

# Окно OpenCV во весь экран
window_name = "Stable Diffusion Gallery"
cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# Флаг для сохранения
current_image = None

def save_image(image):
    timestamp = int(time.time())
    filename = f"generated_{timestamp}.png"
    cv2.imwrite(filename, image)
    print(f"💾 Сохранено: {filename}")

try:
    while True:
        # Выбор случайного стихотворения
        row = df.sample(1).iloc[0]
        prompt = f"{row['Название']}: {row['Стих'][:300]}"

        # Генерация изображения
        result = pipe(prompt)
        image = result.images[0]
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        # Обновляем текущую картинку для сохранения
        current_image = image_cv.copy()

        # Показываем изображение
        cv2.imshow(window_name, image_cv)

        # Проверяем клавиши в течение генерации следующего кадра
        wait_time = 1  # мс между кадрами
        for _ in range(1000):  # 1000 * 1мс ≈ 1с, можно менять
            key = cv2.waitKey(wait_time) & 0xFF
            if key == ord('s') and current_image is not None:
                # Сохраняем в отдельном потоке, чтобы не блокировать цикл
                Thread(target=save_image, args=(current_image.copy(),)).start()
            elif key == 27:  # ESC для выхода
                raise KeyboardInterrupt
        torch.cuda.empty_cache()  # Чистим память GPU для стабильной работы

except KeyboardInterrupt:
    print("🛑 Остановлено пользователем.")
    cv2.destroyAllWindows()
except Exception as e:
    print(f"❌ Ошибка: {e}")
    cv2.destroyAllWindows()
