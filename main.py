import cv2
import numpy as np

import threading
import queue
import time

from deepface import DeepFace
from retinaface import RetinaFace

def normalize_face(image, size=(256, 256)):
    # rilevazione volto
    detections = RetinaFace.detect_faces(image)

    if not isinstance(detections, dict) or len(detections) == 0:
        return None

    # prendi il primo volto
    key = list(detections.keys())[0]
    face = detections[key]

    x1, y1, x2, y2 = face["facial_area"]
    landmarks = face["landmarks"]

    left_eye = landmarks["left_eye"]
    right_eye = landmarks["right_eye"]

    # ritaglio iniziale
    face_img = image[y1:y2, x1:x2]

    # --- ALLINEAMENTO ---
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))

    # centro del volto
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    #M = cv2.getRotationMatrix2D((int(cx), int(cy)), float(angle), 1.0)
    #aligned = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))

    # ritaglio finale
    aligned_face = image[y1:y2, x1:x2]

    # resize finale
    normalized = cv2.resize(aligned_face, size)

    return normalized


def face_verification_worker(frame_queue, stop_event, doc_path, result_dict):
    while not stop_event.is_set():
        try:
            # prendi un frame dalla queue (timeout evita blocco)
            frame = frame_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        try:
            result = DeepFace.verify(
                frame,
                doc_path,
                model_name="ArcFace",
                detector_backend="retinaface",
                enforce_detection=False
            )
            print(result)
            if result["verified"]:
                result_dict["verified"] = True
                stop_event.set()
                return
        except:
            pass


def main(document_image_path="doc.jpg", document_normalized_path="doc_norm.jpg"):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Estrazione volto dal documento...")
    doc = cv2.imread(document_image_path)
    doc_face = normalize_face(doc)

    if doc_face is None:
        print("Nessun volto trovato nel documento.")
        return
    
    cv2.imwrite(document_normalized_path, doc_face)
    print("Volto del documento normalizzato.")

    # QUEUE PER FAR COMUNICARE I THREAD
    frame_queue = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    result_dict = {"verified": False}

    # Avvia thread worker
    worker = threading.Thread(
        target=face_verification_worker,
        args=(frame_queue, stop_event, document_normalized_path, result_dict),
        daemon=True
    )
    worker.start()

    print("Avvio webcam...")

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Verifica Identità (live)", frame)

        try:
            small_frame = cv2.resize(frame, (300, 300))

            if not frame_queue.full():
                frame_queue.put_nowait(small_frame)
        except queue.Full:
            pass

        # ESC per uscire
        if cv2.waitKey(1) & 0xFF == 27:
            stop_event.set()
            break

    cap.release()
    cv2.destroyAllWindows()

    if result_dict["verified"]:
        print("\n✅ FACCIA VERIFICATA — ACCESSO CONSENTITO")
    else:
        print("\n❌ Nessuna corrispondenza trovata.")


if __name__ == "__main__":
    main()