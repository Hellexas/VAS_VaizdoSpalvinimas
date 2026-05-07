import numpy as np
import cv2
import os
import requests

def download_file(url, dest):
    """Parsisiunčia failą, jei jis dar neegzistuoja"""
    if not os.path.exists(dest):
        print(f"Atsisiunčiama {dest} iš {url}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(dest, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Atsisiųsta: {dest}")
    else:
        print(f"Failas {dest} jau egzistuoja.")

def main():
    # Modelių failų pavadinimai
    prototxt = "colorization_deploy_v2.prototxt"
    caffemodel = "colorization_release_v2.caffemodel"
    pts = "pts_in_hull.npy"

    # Nuorodos į modelio failus
    prototxt_url = "https://raw.githubusercontent.com/richzhang/colorization/caffe/colorization/models/colorization_deploy_v2.prototxt"
    # Naudojame oficialią nuorodą
    caffemodel_url = "https://www.dropbox.com/s/dx0qvhhp5hbcx7z/colorization_release_v2.caffemodel?dl=1"
    pts_url = "https://github.com/richzhang/colorization/raw/caffe/colorization/resources/pts_in_hull.npy"

    # Atsisiunčiame failus
    download_file(prototxt_url, prototxt)
    download_file(caffemodel_url, caffemodel)
    download_file(pts_url, pts)

    # Įkeliame modelį
    print("Įkeliamas neuroninis tinklas...")
    try:
        net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
    except Exception as e:
        print(f"Klaida įkeliant modelį: {e}")
        return

    pts_in_hull = np.load(pts)

    # Klasterių centrų paruošimas moduliui
    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")
    pts_in_hull = pts_in_hull.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts_in_hull.astype(np.float32)]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype=np.float32)]

    # Įkeliame nespalvotą vaizdą
    image_path = "image.png"
    if not os.path.exists(image_path):
        print(f"Klaida: Nepavyko rasti failo '{image_path}'. Prašome įsitikinti, kad jis išsaugotas šiuo pavadinimu dabartiniame aplanke.")
        return

    print(f"Apdorojama nuotrauka: '{image_path}'...")
    image = cv2.imread(image_path)
    if image is None:
        print("Klaida nuskaitant vaizdą. Gal failas pažeistas?")
        return

    # Normalizuojame spalvų reikšmes į [0, 1] ruožą
    scaled = image.astype("float32") / 255.0

    # Konvertuojame iš BGR į LAB spalvų erdvę
    lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)

    # L kanalas (šviesumas) keičiamas į modelio reikalaujamą (224x224)
    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50  # Modelio reikalaujama L kanalo normalizacija

    # Praleidžiame L kanalą pro neuroninį tinklą
    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))

    # Prognozuotą 'ab' kanalą atstatome į originalios nuotraukos rezoliuciją
    ab = cv2.resize(ab, (image.shape[1], image.shape[0]))

    # Sujungiame originalų L kanalą su tinklo sugeneruotais ab kanalais
    L_original = cv2.split(lab)[0]
    colorized = np.concatenate((L_original[:, :, np.newaxis], ab), axis=2)

    # Konvertuojame atgal iš LAB į BGR
    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
    colorized = np.clip(colorized, 0, 1)
    colorized = (255 * colorized).astype("uint8")

    # Išsaugome rezultatą
    output_path = "output_colorized.png"
    cv2.imwrite(output_path, colorized)
    print(f"Sėkmingai nuspalvinta! Rezultatas išsaugotas kaip '{output_path}'")

if __name__ == '__main__':
    main()
