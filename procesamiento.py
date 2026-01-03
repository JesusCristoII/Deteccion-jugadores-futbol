import cv2
import numpy as np
import matplotlib.pyplot as plt


bajo_verde = np.array([40,40,20])
alto_verde = np.array([80, 255, 255])

bajo_verde2 = np.array([40,40,40])
alto_verde2 = np.array([80, 255, 255])

def procesa_video(path):
    
    video = cv2.VideoCapture(path)

    fps = int(video.get(cv2.CAP_PROP_FPS))
    ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = (ancho, alto)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(path[:-4]+'_procesado.mp4', fourcc, fps, size)

    while video.isOpened():
        ret, frame = video.read()
        if not ret:
            print('No se reciben más tramas. Saliendo...')
            break
        frame = procesa_imagen(frame)
        out.write(frame)
        # if cv2.waitKey(1) == ord('q'):
        #     break

    video.release()
    out.release()


def procesa_imagen(frame):
    
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    frame_hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

    mascara = cv2.inRange(frame_hsv, bajo_verde, alto_verde)
    
    ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, ee)

    contornos, _ = cv2.findContours(mascara, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    campo = max(contornos, key= cv2.contourArea)

    mascara_campo = cv2.drawContours(np.zeros((frame.shape[0], frame.shape[1]), dtype= np.uint8), [campo], -1, 255, -1)
    campo_frame = cv2.bitwise_and(frame, frame, mask= mascara_campo)
    
    canny = cv2.Canny(campo_frame, 50, 100, apertureSize= 3)

    ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    canny = cv2.dilate(canny, ee)

    contornos, _ = cv2.findContours(canny, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    contornos = [c for c in contornos if 1000 < cv2.contourArea(c) < 10000]

    for c in contornos:

        M = cv2.moments(c)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
        mascara = np.zeros(frame.shape[:2], dtype= np.uint8)
        cv2.drawContours(mascara, [c], -1, 1, -1)
        media_color = cv2.mean(frame, mask= mascara)
        media_color = np.array([np.uint8(media_color[0]), np.uint8(media_color[1]), np.uint8(media_color[2])])


        if not cv2.inRange(cv2.cvtColor(media_color.reshape(1,1,3), cv2.COLOR_RGB2HSV), bajo_verde2, alto_verde2).any():
            cv2.ellipse(frame, (cx, cy+50), (80, 25), 0, 0, 360, (int(media_color[0]), int(media_color[1]), int(media_color[2])), 4)
        # else:
        #     cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)

    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


procesa_video('videos/gol_mundial.mp4')