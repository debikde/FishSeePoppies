import gc
import random
import re
import cv2
import mediapipe as mp
import numpy as np
import torch
import time
import threading
from diffusers import StableDiffusionPipeline
from PIL import Image, ImageDraw, ImageFont
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# Загрузка токенизатора и модели GPT-2
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").to("cuda")

# Загрузка модели генерации изображений
model_name = "stabilityai/stable-diffusion-2-1"
pipe = StableDiffusionPipeline.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    revision="fp16"
).to("cuda")

# Mediapipe
mp_selfie_segmentation = mp.solutions.selfie_segmentation
mp_pose = mp.solutions.pose

segment = mp_selfie_segmentation.SelfieSegmentation(model_selection=1)
pose = mp_pose.Pose()

# Глобальные переменные

current_level = 0
sleep_timer = time.time()
base_sentence = ""
level_sentences_all = ["", "", "", ""]
generated_backgrounds = [np.zeros((512, 512, 3), dtype=np.uint8) for _ in range(4)]


# Загрузка текста
def load_alice_sentences(filepath="alice.txt"):
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    sentences = re.split(r'[.!?]', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences

alice_sentences = load_alice_sentences()

def gpt_generate(text, max_length=25):
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    outputs = model.generate(
        inputs["input_ids"],
        max_length=max_length,
        do_sample=True,
        top_k=40,
        temperature=0.9
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def generate_prompts():
    global base_sentence, level_sentences

    # Укоротим предложение до 5-6 слов
    raw = random.choice(alice_sentences)
    base_sentence = " ".join(raw.split()[:random.randint(5, 6)])
    print(f"[LEVEL 0] Original (trimmed): {base_sentence}")

    try:
        gpt_out = gpt_generate(base_sentence)
    except Exception as e:
        print(f"[GPT ERROR] {e}")
        gpt_out = base_sentence + " (GPT failed)"
    print(f"[LEVEL 1] GPT Generated: {gpt_out}")

    try:
        # Уровень 2: токены словами (расшифровка)
        input_ids = tokenizer.encode(gpt_out)
        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        decoded_tokens_str = " | ".join(tokens)

        # Уровень 3: токены-числа
        token_ids_str = " ".join(str(tid) for tid in input_ids)
    except Exception as e:
        decoded_tokens_str = "(Token decoding failed)"
        token_ids_str = "(Token id failed)"

    print(f"[LEVEL 2] Tokens (words): {decoded_tokens_str}")
    print(f"[LEVEL 3] Tokens (ids):   {token_ids_str}")

    level_sentences = [base_sentence, gpt_out, decoded_tokens_str, token_ids_str]
    return level_sentences

def generate_background(text_description):
    print(f"Generating background for {text_description}")
    try:
        image_result = pipe(
            text_description,
            num_inference_steps=30
        )
        if not image_result.images:
            print("[ERROR] Image not generated")
            return None
        return np.array(image_result.images[0])[:, :, ::-1]
    except Exception as e:
        print(f"[ERROR] Image generation failed: {e}")
        return None


def generate_full_set():
    raw = random.choice(alice_sentences)
    base_sentence = " ".join(raw.split()[:random.randint(5, 6)])

    try:
        gpt_out = gpt_generate(base_sentence)
    except:
        gpt_out = base_sentence + " (GPT failed)"

    try:
        input_ids = tokenizer.encode(gpt_out)
        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        tokens_words = " | ".join(tokens)
        tokens_ids = " ".join(str(tid) for tid in input_ids)
    except:
        tokens_words = "(Token decoding failed)"
        tokens_ids = "(Token id failed)"

    sentences = [base_sentence, gpt_out, tokens_words, tokens_ids]
    images = []

    for sentence in sentences:
        img = generate_background(sentence)
        if img is None:
            img = np.zeros((512, 512, 3), dtype=np.uint8)
        images.append(img)

    return sentences, images
def background_generation():
    while True:
        prompts = generate_prompts()
        gpt_prompt = prompts[1]
        new_bg = generate_background(gpt_prompt)
        if new_bg is not None:
            generated_backgrounds.append(new_bg)
        time.sleep(30)

def pre_generate_backgrounds():
    print("[INIT] Generating initial background...")
    prompts = generate_prompts()
    bg = generate_background(prompts[1])
    if bg is not None:
        generated_backgrounds.append(bg)

# Запуск генерации
print("[INIT] Generating initial full set...")
level_sentences_all, generated_backgrounds = generate_full_set()
print("[INIT] Done. Starting UI...")


def auto_update_every_60s():
    global level_sentences_all, generated_backgrounds
    while True:
        print("[UPDATE] Refreshing content...")
        level_sentences_all, generated_backgrounds = generate_full_set()
        print("[UPDATE] Updated.")
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(60)



threading.Thread(target=auto_update_every_60s, daemon=True).start()

# OpenCV окно
cv2.namedWindow("Dream Simulation", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Dream Simulation", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

cap = cv2.VideoCapture(0)
prev_x, prev_y = None, None
transition_frames = 5
fade_step = 0
current_background = None
next_background = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Can't read from camera")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Фон
    if generated_backgrounds:
        level = current_level % len(generated_backgrounds)
        new_background = generated_backgrounds[level]
    else:
        new_background = np.zeros((h, w, 3), dtype=np.uint8)

    new_background_resized = cv2.resize(new_background, (w, h))

    if current_background is None:
        current_background = new_background_resized.copy()
        next_background = new_background_resized.copy()
    elif not np.array_equal(next_background, new_background_resized):
        next_background = new_background_resized.copy()
        fade_step = 0

    if fade_step < transition_frames:
        alpha = fade_step / transition_frames
        blended_background = cv2.addWeighted(current_background, 1 - alpha, next_background, alpha, 0)
        fade_step += 1
    else:
        blended_background = next_background.copy()
        current_background = next_background.copy()

    new_background_resized = blended_background

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results_segment = segment.process(rgb_frame)
    results_pose = pose.process(rgb_frame)
    mask = results_segment.segmentation_mask
    condition = (mask > 0.5).astype(np.uint8)

    # Движение головы
    if results_pose.pose_landmarks:
        nose = results_pose.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
        nose_x, nose_y = int(nose.x * w), int(nose.y * h)
        if prev_x is not None and prev_y is not None:
            movement = abs(nose_x - prev_x) + abs(nose_y - prev_y)
            if movement < 5:
                if time.time() - sleep_timer > 10:
                    current_level += 1
                    sleep_timer = time.time()
            else:
                current_level = max(0, current_level - 1)
                sleep_timer = time.time()
        prev_x, prev_y = nose_x, nose_y

    frame_no_bg = (frame * condition[:, :, None] + new_background_resized * (1 - condition[:, :, None])).astype(np.uint8)

    # Текст по уровню
    text = level_sentences_all[current_level % 4]
    max_width = 80
    lines = [text[i:i + max_width] for i in range(0, len(text), max_width)]

    frame_pil = Image.fromarray(cv2.cvtColor(frame_no_bg, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(frame_pil)

    font_path = "arial.ttf"  # Убедись, что шрифт поддерживает латиницу
    try:
        pil_font = ImageFont.truetype(font_path, 24)
    except:
        pil_font = ImageFont.load_default()

    y0 = h - 70 - 20 * len(lines)
    for i, line in enumerate(lines):
        y = y0 + i * 30
        draw.text((30, y), line, font=pil_font, fill=(255, 255, 255))

    frame_no_bg = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)

    cv2.imshow("Dream Simulation", frame_no_bg)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
