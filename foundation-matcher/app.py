from flask import Flask, request, jsonify
from sklearn.cluster import KMeans
from PIL import Image
import io, pandas as pd, numpy as np

# Load dataset from the same folder
df = pd.read_csv("foundation_dataset.csv")

app = Flask(__name__)

def get_dominant_color(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_array = np.array(image).reshape((-1,3))
    kmeans = KMeans(n_clusters=1, random_state=0).fit(img_array)
    return kmeans.cluster_centers_[0]

@app.route("/match", methods=["POST"])
def match_foundation():
    file = request.files['image']
    rgb = get_dominant_color(file.read())
    df['Distance'] = np.sqrt(((df[['R','G','B']] - rgb) ** 2).sum(axis=1))
    matches = df.nsmallest(5, 'Distance')
    results = matches.to_dict(orient="records")
    return jsonify({"skin_rgb": rgb.tolist(), "matches": results})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
