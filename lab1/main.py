import matplotlib
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
matplotlib.use('TkAgg')
import numpy as np

# 1. Завантаження набору даних MNIST
print("Завантаження даних...")
mnist = tf.keras.datasets.mnist
(x_train_full, y_train_full), (x_test, y_test) = mnist.load_data()

# 2. Поділ на 3 частини: навчальну, контрольну (validation) та тестову
# Візьмемо 5000 зразків для валідації
x_val = x_train_full[:5000] / 255.0
y_val = y_train_full[:5000]

x_train = x_train_full[5000:] / 255.0
y_train = y_train_full[5000:]

x_test = x_test / 255.0

# 3. Побудова нейронної мережі
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)), # Перетворюємо матрицю 28x28 у плоский вектор
    layers.Dense(128, activation='relu'),  # Прихований шар
    layers.Dropout(0.2),                   # Запобігання перенавчанню
    layers.Dense(10, activation='softmax') # Вихідний шар (10 цифр)
])

# Компіляція
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. Навчання
print("\nПочаток навчання...")
history = model.fit(x_train, y_train,
                    epochs=5,
                    validation_data=(x_val, y_val))

# 5. Оцінка якості
print("\nОцінка на тестових даних:")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f'\nТочність на тестових даних: {test_acc*100:.2f}%')

# Вибираємо випадковий індекс від 0 до 9999
random_index = np.random.randint(0, len(x_test))

predictions = model.predict(x_test)
plt.imshow(x_test[random_index], cmap=plt.cm.binary)
plt.title(f"Індекс: {random_index}, Прогноз: {np.argmax(predictions[random_index])}, Реально: {y_test[random_index]}")
plt.show()