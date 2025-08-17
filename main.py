# draw_canvas.py
# A tiny drawing app with a PIL backing image + a live leaderboard.
# - Left-drag to draw
# - Click "Reset" to clear
# - A right-side panel shows the top-10 digit probabilities (softmax %)
import os.path
import tkinter as tk
import torch
from PIL import Image, ImageDraw, ImageTk
import torchvision.transforms as transforms
from model import ModernLeNet5


# ---------------------------- Preprocessing ----------------------------

def preprocess(img_rgb):
    # Convert to single-channel grayscale first
    img = img_rgb.convert("L")

    # Binarize: white strokes -> 255, background -> 0
    img = img.point(lambda p: 255 if p > 128 else 0)

    # Find bounding box of the digit (if any)
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    # Resize the digit to ~20x20 and center on a 28x28 black canvas
    img = img.resize((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), color=0)
    canvas.paste(img, ((28 - 20) // 2, (28 - 20) // 2))

    # Upscale to 32x32 if the model expects 32
    canvas = canvas.resize((32, 32), Image.Resampling.LANCZOS)

    # Tensor + normalize with MNIST stats
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)) # MNIST mean/std
    ])
    return tfm(canvas).unsqueeze(0)  # [1,1,32,32]


def make_predict_fn(model, device):
    """
    Returns a function: PIL.Image -> list[float] of length 10 (probabilities).
    """
    model.eval()

    def predict(img_pil):
        with torch.no_grad():
            x = preprocess(img_pil).to(device)
            logits = model(x)                    # shape [1, 10]
            probs = torch.softmax(logits, dim=1) # shape [1, 10]
            return probs.squeeze(0).cpu().tolist()  # list of 10 floats
    return predict


# ---------------------------- UI: Drawing App ----------------------------

class DrawingApp:
    def __init__(
        self,
        width=512,
        height=512,
        bg_color="white",
        brush_color="black",
        brush_size=8,
        on_update=None,       # optional external callback with PIL.Image copy
        predict_fn=None,      # optional: PIL.Image -> list[10] probs
    ):
        self.width = width
        self.height = height
        self.bg_color = bg_color
        self.brush_color = brush_color
        self.brush_size = brush_size
        self.on_update = on_update
        self.predict_fn = predict_fn

        # --- Tk root ---
        self.root = tk.Tk()
        self.root.title("Drawable Canvas (PIL-backed)")

        # --- Top controls ---
        top = tk.Frame(self.root)
        top.pack(fill="x")

        self.reset_btn = tk.Button(top, text="Reset", command=self.reset_canvas)
        self.reset_btn.pack(side="left", padx=6, pady=6)

        info = tk.Label(top, text="Left-drag to draw • Press Reset to clear")
        info.pack(side="left", padx=6)

        # --- Main area: canvas (left) + leaderboard (right) ---
        main = tk.Frame(self.root)
        main.pack(fill="both", expand=True, padx=6, pady=6)

        # Drawing canvas
        self.canvas = tk.Canvas(
            main,
            width=self.width,
            height=self.height,
            bg=self.bg_color,
            highlightthickness=1,
            highlightbackground="#ccc",
        )
        self.canvas.pack(side="left", padx=(0, 12))

        # Leaderboard panel
        self.leaderboard_width = 160
        self.leaderboard_bar_w = 140
        self.leaderboard_bar_h = 12

        right = tk.Frame(main)
        right.pack(side="left", fill="y")

        title = tk.Label(right, text="Prediction Leaderboard", font=("TkDefaultFont", 12, "bold"))
        title.pack(anchor="w", pady=(0, 4))

        subtitle = tk.Label(right, text="Top-10 digits (softmax %):", fg="#555")
        subtitle.pack(anchor="w", pady=(0, 8))

        self.rows = []  # list of tuples: (text_label, bar_canvas, bar_rect_id)
        for i in range(10):
            row = tk.Frame(right)
            row.pack(fill="x", pady=2)

            txt = tk.Label(row, text="–", width=16, anchor="w", font=("TkDefaultFont", 10))
            txt.pack(side="left")

            bar = tk.Canvas(row, width=self.leaderboard_bar_w, height=self.leaderboard_bar_h,
                            highlightthickness=0, bg="#eee")
            bar.pack(side="left", padx=6)
            rect = bar.create_rectangle(0, 0, 0, self.leaderboard_bar_h, fill="#4a90e2", width=0)

            self.rows.append((txt, bar, rect))

        # --- PIL backing store ---
        from PIL import Image, ImageDraw, ImageTk  # local import to avoid reordering issues
        self.Image = Image
        self.ImageDraw = ImageDraw
        self.ImageTk = ImageTk

        self.image = self.Image.new("RGB", (self.width, self.height), color=self.bg_color)
        self.drawer = self.ImageDraw.Draw(self.image)

        # Need a PhotoImage to show the PIL image on the Tk Canvas
        self.tk_image = self.ImageTk.PhotoImage(self.image)
        self.canvas_image_id = self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image)

        # Mouse state
        self.is_drawing = False
        self.last_x = None
        self.last_y = None

        # Bindings
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.root.bind("<r>", lambda e: self.reset_canvas())

        # First callback (empty canvas)
        self._emit_update()

    # ---- Mouse handlers ----
    def on_press(self, event):
        self.is_drawing = True
        self.last_x, self.last_y = event.x, event.y
        # Draw a dot in case of click without motion
        self._draw_line(self.last_x, self.last_y, event.x, event.y)

    def on_drag(self, event):
        if not self.is_drawing:
            return
        self._draw_line(self.last_x, self.last_y, event.x, event.y)
        self.last_x, self.last_y = event.x, event.y

    def on_release(self, event):
        self.is_drawing = False
        self.last_x, self.last_y = None, None

    # ---- Drawing + refresh ----
    def _draw_line(self, x0, y0, x1, y1):
        # Draw on the PIL image
        self.drawer.line([(x0, y0), (x1, y1)], fill=self.brush_color, width=self.brush_size, joint="curve")
        # Rounded cap for smoother dots when moving slowly
        r = self.brush_size // 2
        self.drawer.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=self.brush_color, outline=self.brush_color)

        # Update the Tk canvas image preview
        self._refresh_canvas()
        self._emit_update()

    def _refresh_canvas(self):
        self.tk_image = self.ImageTk.PhotoImage(self.image)
        self.canvas.itemconfigure(self.canvas_image_id, image=self.tk_image)

    def _emit_update(self):
        # Update external listener with a copy, if provided
        if callable(self.on_update):
            self.on_update(self.image.copy())

        # Run prediction and refresh leaderboard, if provided
        if callable(self.predict_fn):
            try:
                probs = self.predict_fn(self.image)
                self.update_leaderboard(probs)
            except Exception as e:
                # Avoid crashing UI on occasional inference/preprocess errors
                # You can uncomment for debugging:
                # print("Prediction error:", e)
                pass

    # ---- Leaderboard ----
    def clear_leaderboard(self):
        for lbl, bar, rect in self.rows:
            lbl.config(text="–", font=("TkDefaultFont", 10))
            bar.coords(rect, 0, 0, 0, self.leaderboard_bar_h)

    def update_leaderboard(self, probs):
        """
        probs: iterable of length 10, each in [0,1]
        Displays them sorted descending; 1st place bold.
        """
        if not probs or len(probs) != 10:
            self.clear_leaderboard()
            return

        # Sort digit indices by probability, desc
        order = sorted(range(10), key=lambda i: probs[i], reverse=True)

        # Fill rows according to rank
        for rank, digit in enumerate(order):
            p = float(probs[digit])
            pct = max(0.0, min(100.0, p * 100.0))
            text = f"{rank+1}. {digit} — {pct:.1f}%"
            lbl, bar, rect = self.rows[rank]
            lbl.config(text=text, font=("TkDefaultFont", 10, "bold" if rank == 0 else "normal"))

            # Update bar width
            w = int((pct / 100.0) * self.leaderboard_bar_w)
            bar.coords(rect, 0, 0, w, self.leaderboard_bar_h)

    # ---- Reset ----
    def reset_canvas(self):
        self.image.paste(self.bg_color, [0, 0, self.width, self.height])
        self.drawer = self.ImageDraw.Draw(self.image)
        self._refresh_canvas()
        self.clear_leaderboard()
        self._emit_update()

    # ---- Run loop ----
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    if(os.path.exists("modern_lenet5.pth") is False):
        print("Run train.py first")
        exit(-1)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = ModernLeNet5().to(device)
    model.load_state_dict(torch.load("modern_lenet5.pth", map_location=device))
    model.eval()

    predict_fn = make_predict_fn(model, device)

    app = DrawingApp(
        width=512,
        height=512,
        bg_color="black",
        brush_color="white",
        brush_size=32,
        on_update=None,  # set to None if you don't need callbacks
        predict_fn=predict_fn,             # drives the leaderboard
    )
    app.run()
# ---------------------------- Example usage ----------------------------

# Optional: keep a console print of the top-1 prediction as you draw
