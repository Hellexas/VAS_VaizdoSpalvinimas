import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import os
import threading
import requests

# --- METODAS 1: AI (ECCV16) Spalvinimas ---
def download_file(url, dest):
    """Parsisiunčia failą, jei jis dar neegzistuoja"""
    if not os.path.exists(dest):
        print(f"Atsisiunčiama {dest}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(dest, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

def colorize_ai(image):
    """Naudoja giliojo mokymosi modelį (ECCV16) realistiškam vaizdo nuspalvinimui"""
    prototxt = "colorization_deploy_v2.prototxt"
    caffemodel = "colorization_release_v2.caffemodel"
    pts = "pts_in_hull.npy"

    prototxt_url = "https://raw.githubusercontent.com/richzhang/colorization/caffe/colorization/models/colorization_deploy_v2.prototxt"
    caffemodel_url = "https://www.dropbox.com/s/dx0qvhhp5hbcx7z/colorization_release_v2.caffemodel?dl=1"
    pts_url = "https://github.com/richzhang/colorization/raw/caffe/colorization/resources/pts_in_hull.npy"

    # Užtikriname, kad modeliai yra
    try:
        download_file(prototxt_url, prototxt)
        download_file(caffemodel_url, caffemodel)
        download_file(pts_url, pts)
    except Exception as e:
        print(f"Klaida siunčiant modelį: {e}")
        return image

    net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
    pts_in_hull = np.load(pts)

    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")
    pts_in_hull = pts_in_hull.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts_in_hull.astype(np.float32)]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype=np.float32)]

    scaled = image.astype("float32") / 255.0
    lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)

    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50

    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))

    ab = cv2.resize(ab, (image.shape[1], image.shape[0]))
    L_original = cv2.split(lab)[0]
    colorized = np.concatenate((L_original[:, :, np.newaxis], ab), axis=2)

    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
    colorized = np.clip(colorized, 0, 1)
    return (255 * colorized).astype("uint8")

# --- METODAS 2: Klasikinis Sepia Tinting ---
def colorize_sepia(image):
    """Pritaiko vintažinį Sepia efektą paremtą pikselių šviesumu"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Sukuriame tuščią vaizdą
    sepia = np.zeros_like(image)
    # Sepia transformacijos taisyklės
    sepia[:, :, 0] = gray * 0.272 # Blue
    sepia[:, :, 1] = gray * 0.534 # Green
    sepia[:, :, 2] = gray * 0.893 # Red
    # Apribojame reikšmes iki 255
    sepia = np.clip(sepia, 0, 255).astype(np.uint8)
    return sepia

# --- METODAS 3: Klasikinis Split Toning ---
def colorize_split_toning(image):
    """Pritaiko atspalvius pagal šviesumą: šešėliai melsvi, ryškios vietos gelsvos"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    result = np.zeros_like(image, dtype=np.float32)
    
    # Normalizuojame [0, 1]
    norm_gray = gray / 255.0
    
    # Šešėlių (Shadows) spalva - tamsiai melsva (BGR formatu)
    shadow_color = np.array([150, 50, 20], dtype=np.float32)
    # Šviesių vietų (Highlights) spalva - gelsva/oranžinė (BGR formatu)
    highlight_color = np.array([50, 200, 255], dtype=np.float32)
    
    for i in range(3): # B, G, R kanalams
        # Interpoliuojame tarp šešėlio ir šviesios vietos atspalvių pagal pikselio šviesumą
        result[:, :, i] = (1 - norm_gray) * shadow_color[i] + norm_gray * highlight_color[i]
        
    # Sumaišome su originaliu šviesumu, kad išlaikytume tekstūrą
    result = result * 0.5 + cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) * 0.5
    return np.clip(result, 0, 255).astype(np.uint8)

# --- GUI ---
class ColorizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Vaizdų Spalvinimas (3 Metodai)")
        self.root.geometry("1000x800")
        self.root.configure(bg="#2c3e50")

        self.image_path = "image.png"
        
        # Sukuriame mygtukų rėmelį
        btn_frame = tk.Frame(self.root, bg="#2c3e50")
        btn_frame.pack(pady=10)

        self.btn_select = tk.Button(btn_frame, text="Pasirinkti nuotrauką", command=self.select_image, font=("Arial", 12), bg="#3498db", fg="white")
        self.btn_select.grid(row=0, column=0, padx=10)

        self.btn_colorize = tk.Button(btn_frame, text="Nuspalvinti vaizdą", command=self.start_colorization, font=("Arial", 12), bg="#e74c3c", fg="white")
        self.btn_colorize.grid(row=0, column=1, padx=10)

        self.status_label = tk.Label(self.root, text="Pasiruošęs. Numatytoji nuotrauka: image.png", bg="#2c3e50", fg="white", font=("Arial", 10))
        self.status_label.pack(pady=5)

        # Sukuriame atvaizdavimo rėmelį (2x2 grid)
        self.img_frame = tk.Frame(self.root, bg="#2c3e50")
        self.img_frame.pack(expand=True, fill=tk.BOTH, padx=20, pady=20)

        # Labels for images
        self.lbl_orig = tk.Label(self.img_frame, bg="#2c3e50", text="Originalas", fg="white")
        self.lbl_orig.grid(row=0, column=0, padx=10, pady=10)
        
        self.lbl_ai = tk.Label(self.img_frame, bg="#2c3e50", text="1. AI (Gilusis mokymasis)", fg="white")
        self.lbl_ai.grid(row=0, column=1, padx=10, pady=10)
        
        self.lbl_sepia = tk.Label(self.img_frame, bg="#2c3e50", text="2. Klasikinis: Sepia", fg="white")
        self.lbl_sepia.grid(row=1, column=0, padx=10, pady=10)
        
        self.lbl_split = tk.Label(self.img_frame, bg="#2c3e50", text="3. Klasikinis: Split Toning", fg="white")
        self.lbl_split.grid(row=1, column=1, padx=10, pady=10)

        self.display_image(self.image_path, self.lbl_orig, "Originalas")

    def select_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if path:
            self.image_path = path
            self.status_label.config(text=f"Pasirinkta nuotrauka: {os.path.basename(path)}")
            self.display_image(self.image_path, self.lbl_orig, "Originalas")
            # Išvalome ankstesnius rezultatus
            for lbl in [self.lbl_ai, self.lbl_sepia, self.lbl_split]:
                lbl.config(image='', text=lbl.cget("text").split('\n')[0])

    def display_image(self, img_data, label_widget, title):
        try:
            if isinstance(img_data, str):
                if not os.path.exists(img_data):
                    return
                img = cv2.imread(img_data)
            else:
                img = img_data

            if img is None:
                return

            # Keičiame dydį, kad tilptų 2x2 tinklelyje
            h, w = img.shape[:2]
            max_size = 400
            scale = max_size / max(h, w)
            new_size = (int(w * scale), int(h * scale))
            img_resized = cv2.resize(img, new_size)

            # Konvertuojame į RGB Tkinteriui
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            img_tk = ImageTk.PhotoImage(image=img_pil)

            label_widget.config(image=img_tk, text=title, compound=tk.TOP)
            label_widget.image = img_tk
        except Exception as e:
            print(f"Klaida atvaizduojant: {e}")

    def start_colorization(self):
        if not os.path.exists(self.image_path):
            messagebox.showerror("Klaida", f"Nerastas failas: {self.image_path}")
            return
            
        self.btn_colorize.config(state=tk.DISABLED)
        self.status_label.config(text="Vykdomas spalvinimas (gali užtrukti keliolika sekundžių)...")
        
        # Vykdome naujoje gijoje, kad neužšaldytų GUI
        threading.Thread(target=self.process_images, daemon=True).start()

    def process_images(self):
        try:
            img = cv2.imread(self.image_path)
            
            # 1. AI metodas
            self.status_label.config(text="1/3 Vykdomas AI spalvinimas...")
            res_ai = colorize_ai(img)
            self.root.after(0, self.display_image, res_ai, self.lbl_ai, "1. AI (Gilusis mokymasis)")
            
            # 2. Sepia metodas
            self.status_label.config(text="2/3 Vykdomas Sepia spalvinimas...")
            res_sepia = colorize_sepia(img)
            self.root.after(0, self.display_image, res_sepia, self.lbl_sepia, "2. Klasikinis: Sepia")
            
            # 3. Split Toning metodas
            self.status_label.config(text="3/3 Vykdomas Split Toning spalvinimas...")
            res_split = colorize_split_toning(img)
            self.root.after(0, self.display_image, res_split, self.lbl_split, "3. Klasikinis: Split Toning")
            
            self.root.after(0, self.status_label.config, {"text": "Spalvinimas baigtas sėkmingai!"})
        except Exception as e:
            self.root.after(0, messagebox.showerror, "Klaida", str(e))
            self.root.after(0, self.status_label.config, {"text": "Klaida spalvinant."})
        finally:
            self.root.after(0, self.btn_colorize.config, {"state": tk.NORMAL})

if __name__ == "__main__":
    root = tk.Tk()
    app = ColorizerApp(root)
    root.mainloop()
