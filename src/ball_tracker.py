import cv2
import numpy as np
import time
import serial 

## Generador Kernel Gauss
def kernel_Gauss(t_kernel, sigma):
    """Genera un kernel gaussiano vectorizado."""
    ax = np.linspace(-(t_kernel - 1) / 2., (t_kernel - 1) / 2., t_kernel)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    return kernel / np.sum(kernel)

## Convolucion 2D
def convolucion_2d(Imagen, kernel):
    """
    Convolución 2D vectorizada usando sliding_window_view.
    Sustituto al uso de for's para un procesamiento mas rapido.
    Se ocupa para multiples funciones.
    """
    pad = kernel.shape[0] // 2
    borde = np.pad(Imagen, pad, mode='reflect')
    windows = np.lib.stride_tricks.sliding_window_view(borde, kernel.shape)
    return np.einsum('ijkl,kl->ij', windows, kernel)

## Filtro Gaussiano
def Gaussiano(Imagen, t_kernel, sigma):
    """Aplica filtro gaussiano de forma vectorizada."""
    kernel = kernel_Gauss(t_kernel, sigma)
    return convolucion_2d(Imagen, kernel).astype(Imagen.dtype)

## Umbralizado
def Umbralizado(Imagen, Umbral):
    """
    Umbralización vectorizada: píxel > Umbral se vuelve 255, sino 0.
    Esto para evitar el uso de for's.
    """
    return np.where(Imagen > Umbral, 255, 0).astype(np.uint8)

## Deteccion de Bordes con Diferencias Gaussianas
def deteccion_Bordes(Imagen):
    """
    Detección de bordes utilizando Diferencias Gaussianas (DoG).
    Se aplica un filtro gaussiano con dos sigma diferentes y se resta.
    """
    t_kernel = 5
    sigma1 = 1.0
    sigma2 = 2.0
    brillo = 10.0
    G1 = Gaussiano(Imagen, t_kernel, sigma1)
    G2 = Gaussiano(Imagen, t_kernel, sigma2)
    DoG = np.abs(G1.astype(np.float32) - G2.astype(np.float32)) * brillo
    DoG = np.clip(DoG, 0, 255)
    return DoG.astype(np.uint8)

## Segmenteacion por Conjuntos
def Indentificacion_Conjuntos(Img_Bin):
    """
    Etiquetado de componentes conectados usando propagación  (Convolucion 2D usando sliding_window_view).
    """
    Img_Bin = (Img_Bin > 0).astype(np.int32)
    Img_CCL = np.zeros_like(Img_Bin, dtype=np.int32)
    Img_CCL[Img_Bin == 1] = np.arange(1, np.sum(Img_Bin == 1) + 1)
    
    Cambios = True
    max_val = np.iinfo(np.int32).max
    while Cambios:
        Img_Conj_Old = Img_CCL.copy()
        borde = np.pad(Img_CCL, 1, mode='constant', constant_values=max_val)
        windows = np.lib.stride_tricks.sliding_window_view(borde, (3, 3))
        # Ignorar fondo: cambia ceros por max_val
        No_Fondo = np.where(windows == 0, max_val, windows)
        min_Vecino = np.min(No_Fondo, axis=(-1, -2))
        mascara = (Img_CCL > min_Vecino) & (Img_CCL != 0)
        Img_CCL[mascara] = min_Vecino[mascara]
        Cambios = not np.array_equal(Img_CCL, Img_Conj_Old)
        
    Objetos_Unicos = np.unique(Img_CCL[Img_CCL != 0])
    Img_Conj = np.zeros_like(Img_CCL)
    for new_val, old_val in enumerate(Objetos_Unicos, start=1):
        Img_Conj[Img_CCL == old_val] = new_val
    return Img_Conj, Img_Conj.max()

## Momentos (Centroides)
def Momentos(Img_Conjuntos):
    """
    Calcula los centroides usando los momentos de Hu.
    Vectorizado para optimizacion.
    """
    ys, xs = np.indices(Img_Conjuntos.shape)
    N_Objetos = np.unique(Img_Conjuntos)
    N_Objetos = N_Objetos[N_Objetos != 0]
    Cx = []
    Cy = []
    for x in N_Objetos:
        mascara = (Img_Conjuntos == x)
        M00 = np.sum(mascara)
        if M00 == 0:
            continue
        M10 = np.sum(xs[mascara])
        M01 = np.sum(ys[mascara])
        Cx.append(M10 / M00)
        Cy.append(M01 / M00)
    return np.array(Cx), np.array(Cy)

## Color a Gris
def ColorAGris(Imagen):   # Creo que no era necesario hacerlo funcion
    """Convierte un Imagen BGR a escala de grises."""
    return (Imagen[..., 2] * 0.2989 + Imagen[..., 1] * 0.5870 + Imagen[..., 0] * 0.1140).astype(np.uint8)

### Codigo Principal ###

def main():
    cam = cv2.VideoCapture(0)
    # cam = cv2.VideoCapture('http://192.168.137.210:8080/video')
    if not cam.isOpened():
        print("No se pudo abrir la cámara")
        return
    
    # Configura el puerto serial y la velocidad para el arduino.
    # servo = serial.Serial('COM3', 9600, timeout=1)
    time.sleep(2)  
    
    Error = 0

    while True:
        Activa, Imagen = cam.read()
        if not Activa:
            break

        t_inicio = time.time()
        
        # Obtencion de las dimenciones de la escena
        ancho = cam.get(cv2.CAP_PROP_FRAME_WIDTH)
        alto = cam.get(cv2.CAP_PROP_FRAME_HEIGHT)

        # Conversión a HLS para la detección del rojo
        Img_HLS = cv2.cvtColor(Imagen, cv2.COLOR_BGR2HLS)
        Rojo1_L = np.array([0, 50, 50])
        Rojo1_H = np.array([10, 255, 255])
        RangoRojo1 = cv2.inRange(Img_HLS, Rojo1_L, Rojo1_H)
        Rojo2_L = np.array([170, 50, 50])
        Rojo2_H = np.array([180, 255, 255])
        RangoRojo2 = cv2.inRange(Img_HLS, Rojo2_L, Rojo2_H)
        Imagen_Filtro = cv2.bitwise_or(RangoRojo1, RangoRojo2)

        # Gaussiano y Umbralizacion
        Img_Gauss = Gaussiano(Imagen_Filtro, 7, 30.0)  # con 2 de sigma ya estaba relativamente bien
        Img_Bin = Umbralizado(Img_Gauss, 20) # 20 a 50

        # Detección de bordes (vectorizado)
        Img_Bordes = deteccion_Bordes(Img_Bin)

        # Para acelerar el CCL, hacemos mas pequeña la imagen a procesar.
        escalado = 0.15
        Img_Bin_2 = cv2.resize(Img_Bin, (0, 0), fx=escalado, fy=escalado, interpolation=cv2.INTER_NEAREST)

        # Etiquetado de objetos
        Img_Conjuntos, N_Objetos = Indentificacion_Conjuntos(Img_Bin_2)
        Cx_peq, Cy_peq = Momentos(Img_Conjuntos)

        # Copia de la Imagen Original para mostrar los resultados.
        Img_Final = Imagen.copy()

        # Selecciona el objeto de mayor área y dibuja el centro
        N_Objetos = np.unique(Img_Conjuntos)
        N_Objetos = N_Objetos[N_Objetos != 0]
        
        if N_Objetos.size > 0 and Cx_peq.size > 0:
            # Objeto = True
            
            # Calcular el área (número de píxeles) de cada objeto en la imagen reducida
            Areas = np.array([np.sum(Img_Conjuntos == lbl) for lbl in N_Objetos])
            Indice_Objeto = np.argmax(Areas)
            
            Centroide_X = Cx_peq[Indice_Objeto]
            Centroide_Y = Cy_peq[Indice_Objeto]
            
            # Escalar el centro a la resolución original
            Centro_X = Centroide_X / escalado
            Centro_Y = Centroide_Y / escalado

            # Dibujar el centro del objeto (pelota)
            cv2.drawMarker(Img_Final, (int(Centro_X), int(Centro_Y)), (0, 255, 0),
                           markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2)
            
            # Dibuja una linea para ayudar a localizar el centro de la escena 
            # (con propositos de mover la camara para que el centro en X de la camara coincida con el centroide en X del objeto)
            cv2.line(Img_Final,(int(ancho/2),0),(int(ancho/2),int(alto)),(0,0,150),1)
            print(f'Centro en X = {int(Centro_X)} y  Y = {int(Centro_Y)}')
            Error = int(ancho/2 - Centro_X)
            print(f'Distancia al centro en X = {Error}')
            
        else:  
            Error = 0

        # Manda la posicion del objeto al arduino para mover la camara a su posicion.
        # servo.write((str(Error) + '\n').encode('utf-8'))
        
        # Para marcar los bordes del objeto en la escena original
        Img_Final[:, :, 1] += (Img_Bordes * 40).astype(np.uint8) 
        
        # Mostrado del tiempo de procesamiento con propositos de evaluacion.
        t_procesado = time.time() - t_inicio
        print(f"Tiempo de procesamiento: {t_procesado:.4f} seg.")
        
        # Mostrar resultados
        cv2.imshow("Umbralizado", Img_Bin)
        cv2.imshow("Bordes", Img_Bordes)
        cv2.imshow("Deteccion de Pelota Roja", Img_Final)

        # Tecla para dtener la ejecucion del programa
        if cv2.waitKey(1) & 0xFF == ord('k'):
            break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()