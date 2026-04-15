import os
from urllib.parse import urlparse

from flask import Flask, jsonify, render_template, request
import requests


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg"}

PREDICTION_IMAGE_URL = (
    "https://enfermedadesdeplantas20240260-prediction.cognitiveservices.azure.com/"
    "customvision/v3.0/Prediction/ea46df73-ddd9-4c62-8d08-a8f8c0a12cbd/"
    "classify/iterations/Iteration3/image"
)
PREDICTION_REMOTE_URL = (
    "https://enfermedadesdeplantas20240260-prediction.cognitiveservices.azure.com/"
    "customvision/v3.0/Prediction/ea46df73-ddd9-4c62-8d08-a8f8c0a12cbd/"
    "classify/iterations/Iteration3/url"
)
PREDICTION_KEY = (
    "FmE4tdqtFvrdf7bTSNN5aXbz2NwfjPebudUHkaKWib2tnfH3eGdTJQQJ99CDACYe"
    "BjFXJ3w3AAAIACOGZhhd"
)


def clear_proxy_environment():
    proxy_vars = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]
    for var_name in proxy_vars:
        os.environ.pop(var_name, None)


def mask_secret(secret_value):
    if len(secret_value) <= 8:
        return "*" * len(secret_value)
    return f"{secret_value[:6]}...{secret_value[-6:]}"


def extract_config_details():
    image_parts = PREDICTION_IMAGE_URL.rstrip("/").split("/")
    return {
        "projectId": image_parts[6],
        "iterationName": image_parts[9],
        "predictionHost": urlparse(PREDICTION_IMAGE_URL).netloc,
        "imageEndpoint": PREDICTION_IMAGE_URL,
        "urlEndpoint": PREDICTION_REMOTE_URL,
        "predictionKeyMasked": mask_secret(PREDICTION_KEY),
    }


def get_best_prediction(payload):
    predictions = payload.get("predictions", [])
    if not predictions:
        raise ValueError("El modelo no devolvio predicciones para esta imagen.")

    best_prediction = max(predictions, key=lambda item: item.get("probability", 0))
    tag_name = best_prediction.get("tagName", "Sin clasificacion")
    probability = float(best_prediction.get("probability", 0))
    return tag_name, probability


def is_valid_jpg(image_file):
    filename = (image_file.filename or "").lower()
    content_type = (image_file.content_type or "").lower()
    has_valid_extension = any(filename.endswith(ext) for ext in ALLOWED_EXTENSIONS)
    has_valid_mime_type = not content_type or content_type in ALLOWED_MIME_TYPES
    return has_valid_extension and has_valid_mime_type


def is_valid_image_url(image_url):
    parsed = urlparse(image_url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def is_probably_jpeg(image_bytes):
    if len(image_bytes) < 4:
        return False

    starts_like_jpeg = image_bytes.startswith(b"\xff\xd8")
    ends_like_jpeg = image_bytes.endswith(b"\xff\xd9")
    return starts_like_jpeg and ends_like_jpeg


def create_azure_session():
    session = requests.Session()
    session.trust_env = False
    session.proxies.clear()
    return session


def extract_azure_error_details(response):
    if response is None:
        return "", ""

    try:
        payload = response.json()
    except ValueError:
        return "", response.text.strip()

    return payload.get("code", ""), payload.get("message", "")


def send_image_to_azure(image_bytes):
    headers = {
        "Prediction-Key": PREDICTION_KEY,
        "Content-Type": "application/octet-stream",
    }

    session = create_azure_session()

    response = session.post(
        PREDICTION_IMAGE_URL,
        headers=headers,
        data=image_bytes,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def send_image_url_to_azure(image_url):
    headers = {
        "Prediction-Key": PREDICTION_KEY,
        "Content-Type": "application/json",
    }

    session = create_azure_session()

    response = session.post(
        PREDICTION_REMOTE_URL,
        headers=headers,
        json={"Url": image_url},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"success": True, "status": "ok"})


@app.route("/debug-config")
def debug_config():
    return jsonify({"success": True, "config": extract_config_details()})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_mode = request.form.get("input_mode", "").strip().lower()
        image_url = request.form.get("image_url", "").strip()
        image_file = request.files.get("image")

        if input_mode not in {"file", "url"}:
            input_mode = "url" if image_url else "file"

        if input_mode == "url":
            if not image_url:
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": "Pega una URL de imagen antes de hacer el analisis.",
                        }
                    ),
                    400,
                )

            if not is_valid_image_url(image_url):
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": "La URL de la imagen no es valida. Usa una direccion http o https.",
                        }
                    ),
                    400,
                )

            prediction_data = send_image_url_to_azure(image_url)
        else:
            if image_file is None or image_file.filename == "":
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": "Selecciona una imagen JPG antes de hacer el analisis.",
                        }
                    ),
                    400,
                )

            if not is_valid_jpg(image_file):
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": "Solo se permiten imagenes JPG o JPEG.",
                        }
                    ),
                    400,
                )

            image_bytes = image_file.read()
            if not image_bytes:
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": "El archivo seleccionado esta vacio.",
                        }
                    ),
                    400,
                )

            if not is_probably_jpeg(image_bytes):
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": (
                                "El archivo no contiene una imagen JPG valida o esta dañado. "
                                "Prueba con otro archivo JPEG real."
                            ),
                        }
                    ),
                    400,
                )

            prediction_data = send_image_to_azure(image_bytes)

        tag_name, probability = get_best_prediction(prediction_data)

        return jsonify(
            {
                "success": True,
                "inputMode": input_mode,
                "tagName": tag_name,
                "probability": probability,
                "probabilityText": f"{probability * 100:.2f}%",
            }
        )

    except requests.exceptions.ProxyError:
        app.logger.exception("Error de proxy al conectar con Azure Custom Vision.")
        return (
            jsonify(
                {
                    "success": False,
                    "error": (
                        "La conexion esta siendo interceptada por un proxy local no disponible. "
                        "La app ahora intenta ignorar proxies del sistema; reinicia Flask e intenta de nuevo."
                    ),
                }
            ),
            502,
        )
    except requests.exceptions.HTTPError as error:
        app.logger.exception("Azure Custom Vision respondio con error HTTP.")
        error_code, error_message = extract_azure_error_details(error.response)
        details = (error_message or (error.response.text if error.response is not None else "")).strip()
        status_code = error.response.status_code if error.response is not None else 502

        if status_code == 401:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": (
                            "Azure rechazo la autenticacion (401). "
                            "La Prediction Key es invalida, expiro o no corresponde a este endpoint."
                        ),
                    }
                ),
                401,
            )

        if status_code == 400 and error_code == "BadRequestImageFormat":
            return (
                jsonify(
                    {
                        "success": False,
                        "error": (
                            "Azure no pudo procesar la imagen porque el archivo no es un JPG compatible "
                            "o esta dañado."
                        ),
                    }
                ),
                400,
            )

        if status_code == 400 and error_code == "BadRequestImageUrl":
            return (
                jsonify(
                    {
                        "success": False,
                        "error": (
                            "Azure no pudo descargar la imagen desde esa URL. "
                            "Asegurate de que sea publica, directa y accesible."
                        ),
                    }
                ),
                400,
            )

        return (
            jsonify(
                {
                    "success": False,
                    "error": (
                        "Azure Custom Vision devolvio un error HTTP. "
                        f"Detalle: {details[:300] or 'sin detalle adicional'}"
                    ),
                }
            ),
            502,
        )
    except requests.exceptions.RequestException:
        app.logger.exception("Error al conectar con Azure Custom Vision.")
        return (
            jsonify(
                {
                    "success": False,
                    "error": (
                        "No se pudo conectar con Azure Custom Vision. "
                        "Verifica la conexion a internet o la configuracion del servicio."
                    ),
                }
            ),
            502,
        )
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 500
    except Exception:
        app.logger.exception("Error inesperado al procesar la imagen.")
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Ocurrio un error inesperado al procesar la solicitud.",
                }
            ),
            500,
        )


@app.errorhandler(413)
def file_too_large(_error):
    return (
        jsonify(
            {
                "success": False,
                "error": "La imagen es demasiado grande. Usa un archivo menor a 8 MB.",
            }
        ),
        413,
    )


if __name__ == "__main__":
    clear_proxy_environment()
    port = int(os.environ.get("PORT", "5050"))
    app.run(debug=True, use_reloader=False, host="127.0.0.1", port=port)
