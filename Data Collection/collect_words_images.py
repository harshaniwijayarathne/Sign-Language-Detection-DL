import os
import time
import cv2

WORDS = [
    "hello",
    "thank_you",
    "i_love_you",
    "sorry",
    "yes",
    "no",
    "please",
    "great",
]

SAVE_ROOT = "dataset_images"
IMAGES_PER_WORD = 30        # Per member target (4 members -> ~120/word)
CAPTURE_INTERVAL = 0.25     # Seconds between auto-captured frames
COUNTDOWN_SECONDS = 3       # Prep time before each word starts


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open laptop built-in camera (index 0).")

    try:
        for word in WORDS:
            word_dir = os.path.join(SAVE_ROOT, word)
            os.makedirs(word_dir, exist_ok=True)

            existing = len(
                [
                    f
                    for f in os.listdir(word_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ]
            )
            saved_this_run = 0
            paused = False
            last_capture = 0.0

            # Countdown before starting this word
            start_prep = time.time()
            while time.time() - start_prep < COUNTDOWN_SECONDS:
                ret, frame = cap.read()
                if not ret:
                    continue
                remaining = int(COUNTDOWN_SECONDS - (time.time() - start_prep)) + 1
                cv2.putText(
                    frame,
                    f"GET READY: {word} in {remaining}s",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("Laptop Cam Word Collector", frame)
                if (cv2.waitKey(10) & 0xFF) == ord("q"):
                    return

            while saved_this_run < IMAGES_PER_WORD:
                ret, frame = cap.read()
                if not ret:
                    continue

                now = time.time()
                status = "PAUSED ('p' to resume)" if paused else "AUTO CAPTURING"

                cv2.putText(
                    frame,
                    f"Word: {word} | {saved_this_run}/{IMAGES_PER_WORD} | {status}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    "'p': Pause/Resume | 'n': Next word | 'q': Quit",
                    (15, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow("Laptop Cam Word Collector", frame)

                if not paused and (now - last_capture) >= CAPTURE_INTERVAL:
                    idx = existing + saved_this_run
                    out_path = os.path.join(word_dir, f"{word}_{idx:04d}.jpg")
                    frame = cv2.flip(frame, 1)  # 1 = horizontal flip (un-mirror)
                    cv2.imwrite(out_path, frame)
                    saved_this_run += 1
                    last_capture = now

                key = cv2.waitKey(10) & 0xFF
                if key == ord("q"):
                    return
                elif key == ord("p"):
                    paused = not paused
                elif key == ord("n"):
                    break

        print("Done collecting images for all target words.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
