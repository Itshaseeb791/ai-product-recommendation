# from flask import Flask, request, jsonify
# from sentence_transformers import SentenceTransformer
# from sklearn.metrics.pairwise import cosine_similarity
# import numpy as np
# import pandas as pd

# # ------------------------------------
# # Initialize Flask app
# # ------------------------------------
# app = Flask(__name__)

# # ------------------------------------
# # Load Hugging Face model ONCE
# # ------------------------------------
# model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# # ------------------------------------
# # Recommendation Endpoint
# # ------------------------------------
# @app.route("/recommend", methods=["POST"])
# def recommend_products():
#     try:
#         data = request.get_json()

#         # Validate input
#         if "user_purchases" not in data or "products" not in data:
#             return jsonify({"error": "Invalid input format"}), 400

#         user_purchases = data["user_purchases"]
#         products = data["products"]

#         if not products:
#             return jsonify({"error": "Product list is empty"}), 400

#         # Convert product data to DataFrame
#         df = pd.DataFrame(products)

#         # Validate required fields
#         required_columns = {"product_id", "name", "tags"}
#         if not required_columns.issubset(df.columns):
#             return jsonify({"error": "Missing required product fields"}), 400

#         # ------------------------------------
#         # Encode product tags into embeddings
#         # ------------------------------------
#         tag_embeddings = model.encode(df["tags"].tolist())

#         # ------------------------------------
#         # Get embeddings of purchased products
#         # ------------------------------------
#         purchased_mask = df["product_id"].isin(user_purchases)

#         if purchased_mask.sum() == 0:
#             return jsonify({"error": "No matching purchased products found"}), 400

#         purchased_embeddings = tag_embeddings[purchased_mask]

#         # Create user preference vector (mean of purchased embeddings)
#         user_vector = np.mean(purchased_embeddings, axis=0).reshape(1, -1)

#         # ------------------------------------
#         # Compute cosine similarity
#         # ------------------------------------
#         similarity_scores = cosine_similarity(user_vector, tag_embeddings)[0]

#         df["score"] = similarity_scores

#         # ------------------------------------
#         # Exclude already purchased products
#         # ------------------------------------
#         recommendations = df[~purchased_mask]

#         # Sort by similarity score
#         recommendations = recommendations.sort_values(
#             by="score", ascending=False
#         ).head(5)

#         # ------------------------------------
#         # Prepare response
#         # ------------------------------------
#         response = recommendations[["product_id", "name", "score"]].to_dict(
#             orient="records"
#         )

#         return jsonify(response), 200

#     except Exception as e:
#         return jsonify({"error": str(e)}), 500


# # ------------------------------------
# # Run Flask App
# # ------------------------------------
# if __name__ == "__main__":
#     app.run(debug=True)


from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd

# ------------------------------------
# Initialize Flask app
# ------------------------------------
app = Flask(__name__)

# ------------------------------------
# Load Hugging Face model ONCE
# ------------------------------------
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# ------------------------------------
# Recommendation Endpoint
# ------------------------------------
@app.route("/recommend", methods=["POST"])
def recommend_products():
    try:
        data = request.get_json()

        # Validate input
        if "user_purchases" not in data or "products" not in data:
            return jsonify({"error": "Invalid input format"}), 400

        user_purchases = data["user_purchases"]
        products = data["products"]

        if not products:
            return jsonify({"error": "Product list is empty"}), 400

        # Convert product data to DataFrame
        df = pd.DataFrame(products)

        # Validate required fields
        required_columns = {"product_id", "name", "tags"}
        if not required_columns.issubset(df.columns):
            return jsonify({"error": "Missing required product fields"}), 400

        # ------------------------------------
        # Ensure tags are string
        # ------------------------------------
        df["tags"] = df["tags"].apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))

        # ------------------------------------
        # Encode product tags into embeddings
        # ------------------------------------
        tag_embeddings = model.encode(df["tags"].tolist())

        # ------------------------------------
        # Get embeddings of purchased products
        # ------------------------------------
        purchased_mask = df["product_id"].isin(user_purchases)

        if purchased_mask.sum() == 0:
            return jsonify({"error": "No matching purchased products found"}), 400

        purchased_embeddings = tag_embeddings[purchased_mask]

        # Create user preference vector (mean of purchased embeddings)
        user_vector = np.mean(purchased_embeddings, axis=0).reshape(1, -1)

        # ------------------------------------
        # Compute cosine similarity
        # ------------------------------------
        similarity_scores = cosine_similarity(user_vector, tag_embeddings)[0]
        df["score"] = similarity_scores

        # ------------------------------------
        # Exclude already purchased products
        # Exclude already purchased products
        recommendations = df[~purchased_mask]

        # Filter for scores greater than 0.60
        recommendations = recommendations[recommendations["score"] > 0.60]

        # Sort by similarity score and take top 5
        recommendations = recommendations.sort_values(by="score", ascending=False).head(5)

        # ------------------------------------
        # Prepare response including image and price
        # ------------------------------------
        response = []
        for _, row in recommendations.iterrows():
            response.append({
                "product_id": row["product_id"],
                "name": row["name"],
                "tags": row["tags"],
                "score": float(row["score"]),
                "image": row.get("image", ""),  # optional, default empty string
                "originalPrice": float(row.get("originalPrice", 0)),  # default 0
                "discountedPrice": float(row.get("discountedPrice", row.get("originalPrice", 0)))  # fallback to originalPrice if missing
    })

        return jsonify(response), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ------------------------------------
# Run Flask App
# ------------------------------------
if __name__ == "__main__":
    app.run(debug=True)