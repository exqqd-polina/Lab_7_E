import numpy as np
from PIL import Image
import colorsys

def apply_filter_lpf(image_array, mode='saturation', kernel_size=5):
    if kernel_size == 5:
        kernel = np.array([
            [0, 1, 2, 1, 0],
            [1, 6, 10, 6, 1],
            [2, 10, 16, 10, 2],
            [1, 6, 10, 6, 1],
            [0, 1, 2, 1, 0]
        ], dtype=np.float32)
    elif kernel_size == 3:
        kernel = np.array([
            [1, 2, 1],
            [2, 4, 2],
            [1, 2, 1]
        ], dtype=np.float32)
    kernel = kernel / kernel.sum()

    h, w, c = image_array.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    hsv_array = np.zeros((h, w, 3), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            r = image_array[i, j, 0] / 255.0
            g = image_array[i, j, 1] / 255.0
            b = image_array[i, j, 2] / 255.0
            hsv = colorsys.rgb_to_hsv(r, g, b)
            hsv_array[i, j, 0] = hsv[0] * 360
            hsv_array[i, j, 1] = hsv[1]
            hsv_array[i, j, 2] = hsv[2]

    padded_hsv = np.pad(hsv_array, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode='reflect')
    filtered_hsv = hsv_array.copy()

    if mode == 'saturation':
        channel_idx = 1
    elif mode == 'hue':
        channel_idx = 0
    else:
        channel_idx = 2

    for i in range(h):
        for j in range(w):
            region = padded_hsv[i:i + kh, j:j + kw, channel_idx]
            filtered_value = np.sum(region * kernel)

            if mode == 'hue':
                filtered_value = filtered_value % 360
                filtered_hsv[i, j, 0] = filtered_value
            else:
                filtered_hsv[i, j, channel_idx] = np.clip(filtered_value, 0, 1)

    filtered_rgb = np.zeros_like(image_array, dtype=np.float32)
    for i in range(h):
        for j in range(w):
            h_val = filtered_hsv[i, j, 0] / 360.0
            s_val = filtered_hsv[i, j, 1]
            v_val = filtered_hsv[i, j, 2]
            rgb = colorsys.hsv_to_rgb(h_val, s_val, v_val)
            filtered_rgb[i, j, 0] = rgb[0] * 255
            filtered_rgb[i, j, 1] = rgb[1] * 255
            filtered_rgb[i, j, 2] = rgb[2] * 255

    return np.clip(filtered_rgb, 0, 255).astype(np.uint8)

def apply_filter_hpf_log(image_array, mode='value'):
    log_kernel = np.array([
        [-1, -2, -3, -2, -1],
        [-2, 0, 4, 0, -2],
        [-3, 4, 16, 4, -3],
        [-2, 0, 4, 0, -2],
        [-1, -2, -3, -2, -1]
    ], dtype=np.float32)

    log_kernel = log_kernel / np.sum(np.abs(log_kernel)) if np.sum(np.abs(log_kernel)) != 0 else log_kernel

    h, w, c = image_array.shape
    kh, kw = log_kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    hsv_array = np.zeros((h, w, 3), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            r = image_array[i, j, 0] / 255.0
            g = image_array[i, j, 1] / 255.0
            b = image_array[i, j, 2] / 255.0
            hsv = colorsys.rgb_to_hsv(r, g, b)
            hsv_array[i, j, 0] = hsv[0] * 360
            hsv_array[i, j, 1] = hsv[1]
            hsv_array[i, j, 2] = hsv[2]

    padded_hsv = np.pad(hsv_array, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode='reflect')
    filtered_hsv = hsv_array.copy()

    if mode == 'value':
        channel_idx = 2
        enhancement_factor = 2.0
    elif mode == 'saturation':
        channel_idx = 1
        enhancement_factor = 1.5
    else:
        channel_idx = 0
        enhancement_factor = 1.0

    for i in range(h):
        for j in range(w):
            region = padded_hsv[i:i + kh, j:j + kw, channel_idx]
            log_value = np.sum(region * log_kernel)
            new_value = filtered_hsv[i, j, channel_idx] + log_value * enhancement_factor

            if mode == 'hue':
                new_value = new_value % 360
            else:
                new_value = np.clip(new_value, 0, 1)

            filtered_hsv[i, j, channel_idx] = new_value

    filtered_rgb = np.zeros_like(image_array, dtype=np.float32)
    for i in range(h):
        for j in range(w):
            h_val = filtered_hsv[i, j, 0] / 360.0
            s_val = filtered_hsv[i, j, 1]
            v_val = filtered_hsv[i, j, 2]
            rgb = colorsys.hsv_to_rgb(h_val, s_val, v_val)
            filtered_rgb[i, j, 0] = rgb[0] * 255
            filtered_rgb[i, j, 1] = rgb[1] * 255
            filtered_rgb[i, j, 2] = rgb[2] * 255

    return np.clip(filtered_rgb, 0, 255).astype(np.uint8)

def process_variant_10(image_path):
    img = Image.open(image_path)
    img_array = np.array(img, dtype=np.float32)

    if img_array.ndim == 2:
        img_array = np.stack([img_array, img_array, img_array], axis=-1)
    elif img_array.shape[2] == 4:
        img_array = img_array[:, :, :3]

    h, w, c = img_array.shape
    mid_x = w // 2

    left_half = img_array[:, :mid_x, :].copy()
    right_half = img_array[:, mid_x:, :].copy()

    left_filtered_lpf = apply_filter_lpf(left_half, mode='saturation', kernel_size=5)
    left_filtered_hpf = apply_filter_hpf_log(left_filtered_lpf, mode='value')

    right_filtered_lpf = apply_filter_lpf(right_half, mode='hue', kernel_size=5)
    right_filtered_hpf = apply_filter_hpf_log(right_filtered_lpf, mode='saturation')

    result_array = np.zeros_like(img_array, dtype=np.uint8)
    result_array[:, :mid_x, :] = left_filtered_hpf
    result_array[:, mid_x:, :] = right_filtered_hpf

    blend_width = min(10, mid_x, w - mid_x)
    for i in range(blend_width):
        alpha = i / blend_width
        result_array[:, mid_x - blend_width + i, :] = (
                left_filtered_hpf[:, mid_x - blend_width + i, :] * (1 - alpha) +
                right_filtered_hpf[:, i, :] * alpha
        ).astype(np.uint8)

    return Image.fromarray(result_array)

def save_as_ppm_p3(image, output_path):
    img_array = np.array(image)

    if img_array.ndim == 2:
        h, w = img_array.shape
        rgb_array = np.zeros((h, w, 3), dtype=np.uint8)
        for ch in range(3):
            rgb_array[:, :, ch] = img_array
        img_array = rgb_array
    elif img_array.shape[2] == 4:
        img_array = img_array[:, :, :3]

    h, w, _ = img_array.shape

    with open(output_path, 'w') as f:
        f.write("P3\n")
        f.write(f"{w} {h}\n")
        f.write("255\n")

        for i in range(h):
            line = []
            for j in range(w):
                r, g, b = img_array[i, j][:3]
                line.extend([str(int(r)), str(int(g)), str(int(b))])

            current_line = ""
            for value in line:
                if len(current_line) + len(value) + 1 > 70:
                    f.write(current_line.rstrip() + "\n")
                    current_line = value + " "
                else:
                    current_line += value + " "

            if current_line:
                f.write(current_line.rstrip() + "\n")

def main():
    input_path = "lactose_toler.png"

    try:
        result_img = process_variant_10(input_path)
        output_path = "result.ppm"
        save_as_ppm_p3(result_img, output_path)
        result_img.save("result.png")
        result_img.show()
    except FileNotFoundError:
        print(f"Ошибка: Файл {input_path} не найден в корневой папке проекта!")
    except Exception as e:
        print(f"Ошибка при обработке: {e}")

if __name__ == "__main__":
    main()