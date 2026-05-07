# Vaizdų Spalvinimas (Colorization)

Ši aplikacija leidžia vartotojams patogiai nuspalvinti senas nespalvotas nuotraukas naudojant grafinę vartotojo sąsają (GUI). 

Sistema veikia lokaliai jūsų kompiuteryje (offline) ir siūlo **3 skirtingus spalvinimo metodus**, padedančius pasiekti geriausią rezultatą priklausomai nuo nuotraukos tipo.

## Spalvinimo Metodai

1. **AI (Gilusis mokymasis - ECCV16):**
   Realistiškiausias metodas. Naudoja R. Zhang ir kt. "Colorful Image Colorization" modelį. Neuroninis tinklas išanalizuoja vaizdo semantiką (atpažįsta dangų, žolę, veidus ir t.t.) ir sugeneruoja natūralias spalvas.
2. **Klasikinis - Sepia Tinting:**
   Klasikinis vaizdo apdorojimo metodas, kuris remiasi pikselių šviesumu ir paverčia jį į šiltą, vintažinį "Sepia" atspalvį. Sukuria meniško sendinimo efektą.
3. **Klasikinis - Split Toning:**
   Fotografijoje populiari technika, kai nuotraukos šešėliai (tamsios vietos) nuspalvinami šalta melsva spalva, o šviesios vietos – šilta gelsva spalva. Suteikia vaizdui kinematinį įspūdį.

## Naudojimas

Aplikaciją galite paleisti dviem būdais:

**1. Paleidžiamasis `.exe` failas (Windows):**
Parsisiųskite arba atidarykite `dist/VaizdoSpalvinimas.exe`. Nereikia jokių papildomų diegimų!

**2. Per Python:**
Įdiekite reikalingas bibliotekas:
```bash
pip install -r requirements.txt
```
Tada paleiskite aplikaciją:
```bash
python app.py
```

## Kaip veikia sąsaja?
- Spauskite **"Pasirinkti nuotrauką"**, kad įkeltumėte savo nespalvotą vaizdą (pagal nutylėjimą naudojama `image.png`).
- Spauskite **"Nuspalvinti vaizdą"**, ir sistema automatiškai pritaikys visus 3 metodus bei parodys palyginimą ekrane. Pirmas paleidimas gali užtrukti šiek tiek ilgiau (AI modelis gali būti parsiunčiamas automatiškai, jei jo dar nėra).
