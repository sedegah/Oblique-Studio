<p align="center">
  <img src="web/brand/png/app-icon-dark.png" alt="Oblique" width="96" />
</p>

<h1 align="center">Oblique</h1>

<p align="center">
  <strong>Make blurry, dark, or everyday photos look crystal-clear in one click, right on your PC.</strong>
</p>

---

## About Oblique

Oblique is a photo editor built for people who just want their pictures to look great, without learning complicated software. Drop in a photo, click one button, and watch it turn sharper, clearer, and more vivid. When you want more control, a full set of editing tools is right there waiting for you.

Oblique took about **16 weeks** to design, build, and refine. Every part of it was shaped around one idea: great-looking photos should be fast, private, and easy.

---

## What Oblique Does

- **One-Click Photo Clarity**: Turn blurry, small, or low-quality photos into sharp, detailed pictures automatically. Faces, eyes, hair, and skin all look natural and clear.
- **Instant Background Remover**: Cut out the person or subject in your photo with a single click. Save it with a see-through background, or place it on a clean white, black, or dark backdrop.
- **Ready-Made Looks**: Pick from built-in styles (*Oblique Studio*, *Oblique Night*, *Oblique Portrait*, *Oblique Editorial*, and *Oblique Cinema*), or save your own favorites to use again.
- **Full Editing Tools**: Adjust brightness, shadows, highlights, color, warmth, sharpness, and more. Crop, straighten, flip, rotate, and fix small blemishes whenever you like.
- **Professional Camera Support**: Open photos straight from professional cameras (Canon, Sony, Nikon, Fujifilm, and more) and let Oblique correct lens distortion automatically.
- **Before and After Comparison**: Drag the divider across your photo, or switch to side-by-side view, to see exactly what changed.
- **Private by Design**: Everything happens on your own computer. Your photos are never sent to the internet and never leave your PC.

---

## How to Install

1. Open **ObliqueSetup** .
2. Follow the steps on the screen. Just click **Next** a few times and then **Install**.
3. If you already have an older version of Oblique, the new version installs right on top of it. Your saved looks and settings stay safe.
4. When it finishes, open **Oblique** from your **Start Menu** or the shortcut on your **Desktop**.

That is all it takes. There is nothing else to set up.

---

## How to Use It

1. Open Oblique and click **Upload and Enhance**. You can also drag any photo straight into the window.
2. Oblique improves your photo automatically and shows you a **before and after** slider so you can see the difference right away.
3. Want to remove the background? Click **Remove BG** at the top of the window.
4. Want more control? Use the sliders on the right side to fine-tune the look.
5. **Right-click anywhere on your photo** to save it as a **PNG**, **JPEG**, **WebP**, or **TIFF** file.

Every photo you save is placed neatly in your **Pictures** folder, inside a folder called **Oblique**. Oblique creates that folder for you.

---

## Handy Shortcuts

| Press | What it does |
|---|---|
| `Ctrl + O` | Open a photo |
| `Ctrl + U` | One-click photo enhance |
| `Ctrl + S` | Save your photo |
| `Ctrl + Z` and `Ctrl + Y` | Undo and redo |
| Hold `Space` | Peek at the original photo |
| `\` | Show or hide the before and after divider |
| `0` and `1` | Fit the photo to the window, or view it at full size |

---

## What Your Computer Needs

- **Windows 10 or Windows 11** (64-bit)
- **A graphics card with at least 2 GB of video memory.** This is needed for the full photo-clarity features to run smoothly. Most gaming laptops and desktops made in the last several years have this.
- **8 GB of memory (RAM)** is recommended

---

## Tips for the Best Results

- Start with **Upload and Enhance**. It works well on most photos with no changes needed.
- For portraits, leave **face restoration** switched on so eyes and skin look natural.
- If a photo looks too strong, simply move the sliders back, or press **Ctrl + Z** to undo.
- Small or old photos benefit the most from one-click enhancement.

---

## Run From Source

The Python entry points live in `src/`:

- `src/server.py` — FastAPI backend
- `src/oblique_desktop.py` — native desktop launcher
- `src/train.py` — ObliqueNet training entry point
- `src/requirements.txt` — Python dependencies

From the project root:

```powershell
cd C:\Users\sedki\Desktop\Oblique

# Optional: install dependencies into the project environment
.\.venv\Scripts\python.exe -m pip install -r src\requirements.txt

# Run the backend (port 8000)
.\.venv\Scripts\python.exe src\server.py
# or: .\.venv\Scripts\python.exe -m uvicorn src.server:app --host 127.0.0.1 --port 8000

# Run the desktop launcher from source
.\.venv\Scripts\python.exe src\oblique_desktop.py

# Show training options
.\.venv\Scripts\python.exe src\train.py --help

# Rebuild the packaged app / installer
.\scripts\build_oblique.ps1 -SkipVenvSetup
```

All three Python entry points add the project root to `sys.path` themselves,
so they can also be launched from another folder by using their full path.
Data, web assets, weights, and presets still resolve against the project root.

---

## Need Help?

- **Photo will not open?** Make sure it is a common photo file such as JPG, PNG, WebP, TIFF, or a camera RAW file.
- **Enhancing feels slow?** Close other heavy programs like games or video editors and try again.
- **Cannot find your saved photos?** Open your **Pictures** folder and look for the **Oblique** folder.

---

<p align="center">
  Made with care over 16 weeks.<br />
  <strong>Oblique</strong>
</p>
