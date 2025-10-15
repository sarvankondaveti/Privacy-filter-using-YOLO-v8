# import cv2
# import numpy as np
# import os
# from ultralytics import YOLO
# import face_recognition

# class PrivacyFilter:
#     def __init__(self, model_path="yolov8m-face-lindevs.pt"):
#         self.model = YOLO(model_path)

#     def _get_all_face_encodings(self, folder_path):
#         encodings = []
#         for filename in os.listdir(folder_path):
#             if filename.lower().endswith((".jpg", ".jpeg", ".png")):
#                 path = os.path.join(folder_path, filename)
#                 image = face_recognition.load_image_file(path)
#                 face_encs = face_recognition.face_encodings(image)
#                 if face_encs:
#                     encodings.append(face_encs[0])
#                 else:
#                     print(f"⚠️ No face found in {filename}")
#         return encodings

#     def _apply_circular_blur(self, image, results, known_face_encodings=[], tolerance=0.62):
#         for r in results:
#             for box in r.boxes:
#                 x1, y1, x2, y2 = map(int, box.xyxy[0])
#                 width = x2 - x1
#                 height = y2 - y1
#                 center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
#                 new_width = int(width * 1.5)
#                 new_height = int(height * 1.5)

#                 x1_new = max(center_x - new_width // 2, 0)
#                 y1_new = max(center_y - new_height // 2, 0)
#                 x2_new = min(center_x + new_width // 2, image.shape[1])
#                 y2_new = min(center_y + new_height // 2, image.shape[0])

#                 face = image[y1_new:y2_new, x1_new:x2_new]
#                 skip = False

#                 if known_face_encodings:
#                     rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
#                     encodings = face_recognition.face_encodings(rgb_face)
#                     if not encodings:
#                         print("⚠️ Skipping face: no encoding generated.")
#                         continue
#                     for known in known_face_encodings:
#                         if face_recognition.compare_faces([known], encodings[0], tolerance)[0]:
#                             skip = True
#                             break
#                 if skip:
#                     continue

#                 blurred_face = cv2.GaussianBlur(face, (99, 99), 30)
#                 mask = np.zeros_like(face, dtype=np.uint8)
#                 center = (face.shape[1] // 2, face.shape[0] // 2)
#                 radius = min(face.shape[1], face.shape[0]) // 2
#                 cv2.circle(mask, center, radius, (255, 255, 255), -1)
#                 face_with_circle_blur = cv2.bitwise_and(blurred_face, mask)
#                 mask_inv = cv2.bitwise_not(mask)
#                 original_face = cv2.bitwise_and(face, mask_inv)
#                 final_face = cv2.add(original_face, face_with_circle_blur)
#                 image[y1_new:y2_new, x1_new:x2_new] = final_face

#         return image

#     def process_photo(self, input_path, output_path="output_blurred_image.jpg", known_faces_folder=None):
#         image = cv2.imread(input_path)
#         results = self.model(image)
#         known_face_encodings = self._get_all_face_encodings(known_faces_folder) if known_faces_folder else []
#         blurred_image = self._apply_circular_blur(image, results, known_face_encodings)
#         cv2.imwrite(output_path, blurred_image)
#         print(f"✅ Image processed and saved at: {output_path}")

#     def process_video(self, input_path, output_path="output_blurred_video.mp4", known_faces_folder=None):
#         cap = cv2.VideoCapture(input_path)
#         if not cap.isOpened():
#             print("❌ Error: Cannot open video file.")
#             return

#         frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#         fps = cap.get(cv2.CAP_PROP_FPS)
#         fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#         out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

#         known_face_encodings = self._get_all_face_encodings(known_faces_folder) if known_faces_folder else []

#         frame_count = 0
#         while cap.isOpened():
#             ret, frame = cap.read()
#             if not ret:
#                 break
#             results = self.model(frame)
#             processed_frame = self._apply_circular_blur(frame, results, known_face_encodings)
#             out.write(processed_frame)

#             frame_count += 1
#             if frame_count % 10 == 0:
#                 print(f"🌀 Processed {frame_count} frames...")

#         cap.release()
#         out.release()
#         print(f"✅ Video processed and saved at: {output_path}")


import cv2
import numpy as np
import os
import face_recognition
import shutil
from ultralytics import YOLO

class PrivacyFilter:
    def __init__(self, model_path="yolov8m-face.pt"):
        self.model = YOLO(model_path)

    def _get_all_face_encodings(self, folder_path):
        encodings = []
        for filename in os.listdir(folder_path):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                path = os.path.join(folder_path, filename)
                image = face_recognition.load_image_file(path)
                face_encs = face_recognition.face_encodings(image)
                if face_encs:
                    encodings.append(face_encs[0])
        return encodings

    def _apply_circular_blur(self, image, results, known_face_encodings=[], tolerance=0.65):
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                width = x2 - x1
                height = y2 - y1
                center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                new_width = int(width * 1.5)
                new_height = int(height * 1.5)

                x1_new = max(center_x - new_width // 2, 0)
                y1_new = max(center_y - new_height // 2, 0)
                x2_new = min(center_x + new_width // 2, image.shape[1])
                y2_new = min(center_y + new_height // 2, image.shape[0])

                face = image[y1_new:y2_new, x1_new:x2_new]
                skip = False

                if known_face_encodings:
                    rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                    encodings = face_recognition.face_encodings(rgb_face)
                    if encodings:
                        for known in known_face_encodings:
                            if face_recognition.compare_faces([known], encodings[0], tolerance)[0]:
                                skip = True
                                break
                if skip:
                    continue

                blurred_face = cv2.GaussianBlur(face, (99, 99), 30)
                mask = np.zeros_like(face, dtype=np.uint8)
                center = (face.shape[1] // 2, face.shape[0] // 2)
                radius = min(face.shape[1], face.shape[0]) // 2
                cv2.circle(mask, center, radius, (255, 255, 255), -1)
                face_with_circle_blur = cv2.bitwise_and(blurred_face, mask)
                mask_inv = cv2.bitwise_not(mask)
                original_face = cv2.bitwise_and(face, mask_inv)
                final_face = cv2.add(original_face, face_with_circle_blur)
                image[y1_new:y2_new, x1_new:x2_new] = final_face

        return image

    def process_photo(self, input_path, output_path="output.jpg", known_faces_folder=None):
        image = cv2.imread(input_path)
        results = self.model(image)
        known_face_encodings = self._get_all_face_encodings(known_faces_folder) if known_faces_folder else []
        blurred_image = self._apply_circular_blur(image, results, known_face_encodings)
        cv2.imwrite(output_path, blurred_image)

    def process_video(self, input_path, output_path="output.mp4", known_faces_folder=None):
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print("Error: Cannot open video.")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        # Temporary raw output path
        temp_output = output_path.replace(".mp4", "_raw.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))

        known_face_encodings = self._get_all_face_encodings(known_faces_folder) if known_faces_folder else []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = self.model(frame)
            processed_frame = self._apply_circular_blur(frame, results, known_face_encodings)
            out.write(processed_frame)

        cap.release()
        out.release()

        # Just move the raw video file to final output path (no ffmpeg)
        shutil.move(temp_output, output_path)