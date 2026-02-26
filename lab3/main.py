import matplotlib
matplotlib.use('TkAgg')

import cv2
import numpy as np
import matplotlib.pyplot as plt

def create_panorama(left_img_path, right_img_path):
    # 1. Завантаження зображень
    img_left = cv2.imread(left_img_path)
    img_right = cv2.imread(right_img_path)

    if img_left is None or img_right is None:
        raise ValueError("Не вдалося завантажити зображення.")

    img_left_rgb = cv2.cvtColor(img_left, cv2.COLOR_BGR2RGB)
    img_right_rgb = cv2.cvtColor(img_right, cv2.COLOR_BGR2RGB)

    gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    # 2. Використовуємо SIFT
    sift = cv2.SIFT_create()
    keypoints_left, descriptors_left = sift.detectAndCompute(gray_left, None)
    keypoints_right, descriptors_right = sift.detectAndCompute(gray_right, None)

    # 3. Співставлення точок з пошуком двох найближчих сусідів (k=2)
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(descriptors_left, descriptors_right, k=2)

    # 4. Фільтрація хибних співпадінь (Lowe's ratio test)
    # Залишаємо тільки ті точки, в яких алгоритм впевнений на 100%
    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    if len(good_matches) < 10:
        raise ValueError("Знайдено замало спільних точок для зшивання! Спробуй зробити фото з більшим перекриттям.")

    # Малюємо хороші співпадіння
    matched_img = cv2.drawMatches(img_left_rgb, keypoints_left, img_right_rgb, keypoints_right, good_matches[:50], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    # 5. Виділяємо координати відфільтрованих точок
    pts_left = np.float32([keypoints_left[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts_right = np.float32([keypoints_right[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # 6. Метод RANSAC та реєстрація
    matrix, mask = cv2.findHomography(pts_right, pts_left, cv2.RANSAC, 5.0)

    # 7. Зшивання
    h_left, w_left = img_left.shape[:2]
    h_right, w_right = img_right.shape[:2]

    # Створюємо широке полотно
    panorama_width = w_left + w_right
    panorama_height = max(h_left, h_right)

    # Трансформуємо праве зображення
    panorama = cv2.warpPerspective(img_right_rgb, matrix, (panorama_width, panorama_height))

    # Накладаємо ліве
    panorama[0:h_left, 0:w_left] = img_left_rgb

    # 8. Обрізаємо чорний фон (надійний метод)
    gray_pano = cv2.cvtColor(panorama, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray_pano, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        final_panorama = panorama[y:y+h, x:x+w]
    else:
        final_panorama = panorama

    return matched_img, final_panorama

# ==========================================
# ЗАПУСК ПРОГРАМИ
# ==========================================
try:
    print("Обробка зображень та побудова панорами...")
    matched_features, result_panorama = create_panorama('left.jpg', 'right.jpg')

    plt.figure(figsize=(15, 5))
    plt.imshow(matched_features)
    plt.title("Співставлення локальних ознак (SIFT + Lowe's Filter)")
    plt.axis('off')

    plt.figure(figsize=(15, 7))
    plt.imshow(result_panorama)
    plt.title("Готова панорама (після RANSAC та зшивання)")
    plt.axis('off')

    plt.show()

except Exception as e:
    print(f"\nСталася помилка: {e}")