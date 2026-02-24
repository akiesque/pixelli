from flask import Flask, render_template, request, send_file
from pixelate import load_model, pixelify
from io import BytesIO

app = Flask(__name__)
model = load_model()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/pixelate", methods=["POST"])
def pixelate_route():
    file = request.files["image"]
    pixel_size = int(request.form.get("pixel_size", 8))
    scale_factor = int(request.form.get("scale_factor", 4))

    output = pixelify(model, file, pixel_size=pixel_size, scale_factor=scale_factor)

    buf = BytesIO()
    output.save(buf, format="PNG")
    buf.seek(0)

    return send_file(buf, mimetype="image/png")
    
if __name__ == "__main__":
    app.run(debug=True)
