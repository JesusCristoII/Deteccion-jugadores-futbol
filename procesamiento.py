import cv2
import numpy as np
import matplotlib.pyplot as plt


# Rangos de verde en HSV
bajo_verde = np.array([35, 50, 100])
alto_verde = np.array([70, 255, 255])

bajo_verde2 = np.array([35, 70, 100])
alto_verde2 = np.array([70, 255, 255])


def procesa_video(path):
    # Leemos el vídeo
    video = cv2.VideoCapture(path)

    fps = int(video.get(cv2.CAP_PROP_FPS))
    ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = (ancho, alto)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(path[:-4]+'_procesado.mp4', fourcc, fps, size)

    # Preprocesamos cada frame
    while video.isOpened():
        ret, frame = video.read()
        if not ret:
            print('No se reciben más tramas. Saliendo...')
            break
        frame_pre = preprocesa_imagen(frame)
        frame = procesa_imagen(frame, frame_pre)
        out.write(frame)
        # if cv2.waitKey(1) == ord('q'):
        #     break

    video.release()
    out.release()


# Preprocesa la imagen con el campo recortado
def preprocesa_imagen(frame):
    # Convertir a RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Preprocesamos la imagen con filtro gaussiano
    frame = cv2.GaussianBlur(frame, (7, 7), 0)

    # Convertir a HSV
    frame_hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

    # Umbralizamos la imagen HSV según el color verde
    mascara = cv2.inRange(frame_hsv, bajo_verde, alto_verde)

    # Nos quedamos con el contorno más grande (el campo de fútbol)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contornos:
        areas = [int(cv2.contourArea(contornos[i])) for i in range(len(contornos))]
        i_max = int(np.argmax(areas))
    mascara = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.drawContours(mascara, contornos, i_max, 255, -1)

    mascara = cv2.bitwise_not(mascara)
    
    # Nos quedamos con el contorno más grande (el campo de fútbol)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contornos:
        areas = [int(cv2.contourArea(contornos[i])) for i in range(len(contornos))]
        i_max = int(np.argmax(areas))
    mascara = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.drawContours(mascara, contornos, i_max, 255, -1)

    # Formamos la imagen solo con el campo
    mascara = cv2.bitwise_not(mascara)

    # Filtrado morfológico para eliminar ruido
    ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (87, 87))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, ee)
    
    # Las partes que no pertenecen al campo se pintan de color verde
    frame_pre = cv2.bitwise_and(frame, frame, mask=mascara)
    frame_pre[mascara == 0] = (0, 255, 0)

    return frame_pre


def procesa_imagen(frame, frame_pre):
    # Convertir el frame a RGB y HSV
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_hsv = cv2.cvtColor(frame_pre, cv2.COLOR_RGB2HSV)

    # Umbralizamos la imagen HSV según el color verde
    mascara = cv2.inRange(frame_hsv, bajo_verde2, alto_verde2)

    # Obtenemos los contornos dentro del campo
    mascara = cv2.bitwise_not(mascara)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Obtenemos el contorno con mayor circularidad (balón)
    list_circ = []
    for c in contornos:
        area = cv2.contourArea(c)
        if area > 40 and area < 220: # No marcar ruido
            perimetro = cv2.arcLength(c, True)
            if perimetro > 0:
                circularidad = 4 * np.pi * area / (perimetro ** 2)
                list_circ.append(circularidad)
            else:
                list_circ.append(0)
        else:
            list_circ.append(0)
    
    # Dibujamos un círculo rojo para marcar el balón
    i_max = int(np.argmax(list_circ))
    if list_circ[i_max] >= 0.75: # No marcar ruido
        x, y, w, h = cv2.boundingRect(contornos[i_max])
        cx = int(x + w / 2)
        cy = int(y + h / 2)
        radio = int(max(w, h) / 2)
        cv2.circle(frame, (cx, cy), radio, (255, 0, 0), 5)

    # Marcamos los contornos de los jugadores
    for i in range(len(contornos)):
        if i != i_max or list_circ[i_max] < 0.75: # No marcar el balón de nuevo
            area = cv2.contourArea(contornos[i])
            if area > 300 and area < 11000: # No marcar ruido

                x, y, w, h = cv2.boundingRect(contornos[i])
                if w / h < 1.1 and h / w < 4.2: # Contorno con forma de rectángulo vertical

                    # Calculamos el color medio del jugador
                    mascara = np.zeros(frame.shape[:2], dtype= np.uint8)
                    cv2.drawContours(mascara, contornos, i, 1, -1)
                    media_color = cv2.mean(frame, mask=mascara)
                    media_color = np.array([np.uint8(media_color[0]), np.uint8(media_color[1]), np.uint8(media_color[2])])

                    # Calculamos el centro del contorno
                    M = cv2.moments(contornos[i])
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])

                    # Dibujamos una elipse debajo del jugador detectado
                    if not cv2.inRange(cv2.cvtColor(media_color.reshape(1,1,3), cv2.COLOR_RGB2HSV), bajo_verde2, alto_verde2).any():
                        cv2.ellipse(frame, (cx, cy+50), (50, 20), 0, 0, 360, (int(media_color[0]), int(media_color[1]), int(media_color[2])), 5)
                    # else:
                    #     cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)

    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


procesa_video('videos/gol_clasico.mp4')