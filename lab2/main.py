import matplotlib
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
import cv2
from skimage.restoration import denoise_tv_chambolle
from scipy.ndimage import rotate

matplotlib.use('TkAgg')

# ==========================================
# ЧАСТИНА 1: НАВЧАННЯ МОДЕЛІ
# ==========================================
print("Завантаження даних MNIST...")
mnist = tf.keras.datasets.mnist
(x_train_full, y_train_full), (x_test, y_test) = mnist.load_data()

x_val = x_train_full[:5000] / 255.0
y_val = y_train_full[:5000]
x_train = x_train_full[5000:] / 255.0
y_train = y_train_full[5000:]
x_test = x_test / 255.0

model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("\nПочаток навчання моделі...")
history = model.fit(x_train, y_train, epochs=3, validation_data=(x_val, y_val))

# ==========================================
# ЧАСТИНА 2
# ==========================================
def prepare_image(image_path):
    # Завантажуємо в градаціях сірого
    # 1. Завантажуємо зображення
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Не вдалося відкрити: {image_path}")

    # 2. Робимо інверсію (цифра стає світлою, папір - темним)
    img = cv2.bitwise_not(img)

    #Поріг Оцу
    # Він автоматично знаходить межу між фоном і цифрою, роблячи фон 100% чорним, а цифру 100% білою
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Знаходимо межі цифри, щоб відцентрувати її
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        # Вирізаємо саму цифру
        digit_cropped = thresh[y:y+h, x:x+w]

        # Створюємо новий ідеально чорний квадрат з відступами
        size = max(w, h)
        padded_size = int(size * 1.5)
        square_img = np.zeros((padded_size, padded_size), dtype=np.uint8)

        # Вставляємо цифру рівно по центру
        x_offset = (padded_size - w) // 2
        y_offset = (padded_size - h) // 2
        square_img[y_offset:y_offset+h, x_offset:x_offset+w] = digit_cropped
    else:
        square_img = thresh

    # 5. Стискаємо до стандарту MNIST (28x28)
    img_resized = cv2.resize(square_img, (28, 28), interpolation=cv2.INTER_AREA)

    # 6. Нормалізуємо до [0, 1]
    img_normalized = img_resized / 255.0

    # 7. Очистка від шумів
    img_denoised = denoise_tv_chambolle(img_normalized, weight=0.1)

    return img_denoised

def recognize_with_rotation(model, img):
    best_prediction = -1
    highest_probability = -1.0
    best_angle = 0
    best_img_rotated = None

    angles = range(0, 360, 10)

    for angle in angles:
        rotated = rotate(img, angle, reshape=False, cval=0.0, mode='constant')
        input_data = np.expand_dims(rotated, axis=0)
        predictions = model.predict(input_data, verbose=0)[0]

        max_prob = np.max(predictions)
        predicted_digit = np.argmax(predictions)

        if max_prob > highest_probability:
            highest_probability = max_prob
            best_prediction = predicted_digit
            best_angle = angle
            best_img_rotated = rotated

    return best_prediction, highest_probability, best_angle, best_img_rotated

# ==========================================
# ЧАСТИНА 3: ТЕСТУВАННЯ
# ==========================================
MY_PHOTO_PATH = "2.jpg"

try:
    print(f"\nОбробка фотографії {MY_PHOTO_PATH}...")
    processed_image = prepare_image(MY_PHOTO_PATH)
    digit, prob, angle, final_image = recognize_with_rotation(model, processed_image)

    print(f"Найімовірніша цифра: {digit}")
    print(f"Впевненість мережі: {prob*100:.2f}%")
    print(f"Знайдений оптимальний кут: {angle}°")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(processed_image, cmap='gray')
    axes[0].set_title("Після очистки ROF (0°)")
    axes[1].imshow(final_image, cmap='gray')
    axes[1].set_title(f"Найкращий результат ({angle}°)\nПрогноз: {digit}")
    plt.show()

except Exception as e:
    print(f"\nСталася помилка: {e}")