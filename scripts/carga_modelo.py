"""Carga segura y verificación del modelo congelado pipeline_campeon_v1.joblib."""

import hashlib
import logging
from pathlib import Path

import joblib
from sklearn.preprocessing import OneHotEncoder

logger = logging.getLogger(__name__)

# Rutas canónicas del modelo congelado y su huella SHA-256
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_MODELO_CONGELADO = RAIZ_PROYECTO / "modelos" / "pipeline_campeon_v1.joblib"
RUTA_SHA256_CONGELADO = RAIZ_PROYECTO / "modelos" / "pipeline_campeon_v1.sha256"


def calcular_sha256(ruta_archivo: Path) -> str:
    """Calcula el resumen SHA-256 en hexadecimal mayúsculas de un archivo."""
    hasher = hashlib.sha256()
    with open(ruta_archivo, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(1 << 20), b""):
            hasher.update(bloque)
    return hasher.hexdigest().upper()


def _verificar_huella_sha256(ruta_modelo: Path, ruta_hash: Path) -> str:
    """Compara la huella SHA-256 real del .joblib contra el archivo .sha256."""
    if not ruta_modelo.exists():
        raise FileNotFoundError(f"No se encontró el modelo congelado en: {ruta_modelo}")
    if not ruta_hash.exists():
        raise FileNotFoundError(f"No se encontró el archivo de huella SHA-256 en: {ruta_hash}")

    contenido_hash = ruta_hash.read_text(encoding="utf-8").strip()
    if not contenido_hash:
        raise ValueError(f"El archivo SHA-256 está vacío: {ruta_hash}")

    hash_esperado = contenido_hash.split()[0].upper()
    hash_calculado = calcular_sha256(ruta_modelo)

    if hash_calculado != hash_esperado:
        raise ValueError(
            "La huella SHA-256 del modelo congelado no coincide. "
            f"Esperada: {hash_esperado} | Calculada: {hash_calculado}"
        )
    return hash_calculado


def _localizar_one_hot_encoders(estimador_calibrado) -> list[OneHotEncoder]:
    """Obtiene los OneHotEncoder dentro del preprocesador de un calibrador."""
    encoders = []
    estimador = getattr(estimador_calibrado, "estimator", estimador_calibrado)
    pasos = getattr(estimador, "named_steps", {})

    for paso in pasos.values():
        if hasattr(paso, "named_transformers_"):
            for transformador in paso.named_transformers_.values():
                if isinstance(transformador, OneHotEncoder):
                    encoders.append(transformador)
                elif hasattr(transformador, "named_steps"):
                    for subpaso in transformador.named_steps.values():
                        if isinstance(subpaso, OneHotEncoder):
                            encoders.append(subpaso)
    return encoders


def cargar_modelo_congelado(
    ruta_modelo: Path | None = None,
    ruta_hash: Path | None = None,
):
    """Verifica el SHA-256 del .joblib, asegura handle_unknown='ignore' en memoria y devuelve (modelo, categorias)."""
    ruta_m = Path(ruta_modelo) if ruta_modelo is not None else RUTA_MODELO_CONGELADO
    ruta_h = Path(ruta_hash) if ruta_hash is not None else RUTA_SHA256_CONGELADO

    # 1. Verificación criptográfica de integridad antes de cargar
    huella = _verificar_huella_sha256(ruta_m, ruta_h)
    logger.info("Huella SHA-256 verificada para %s: %s", ruta_m.name, huella)

    # 2. Carga del paquete congelado sin modificar el archivo en disco
    paquete = joblib.load(ruta_m)
    if isinstance(paquete, dict) and "modelo" in paquete:
        modelo = paquete["modelo"]
        metadatos = dict(paquete.get("metadatos", {}))
    else:
        modelo = paquete
        metadatos = {}

    # 3. Recorrer los calibradores hasta el OneHotEncoder y garantizar handle_unknown='ignore' en memoria
    categorias_conocidas: dict[str, list[str]] = {}
    ajustes_registrados = 0
    calibradores = getattr(modelo, "calibrated_classifiers_", [])

    for idx_cal, cal in enumerate(calibradores):
        for ohe in _localizar_one_hot_encoders(cal):
            if ohe.get_params().get("handle_unknown") != "ignore":
                ohe.set_params(handle_unknown="ignore")
                ajustes_registrados += 1
                mensaje = (
                    f"[carga_modelo] Calibrador {idx_cal}: se ajustó en memoria "
                    "OneHotEncoder.set_params(handle_unknown='ignore') sin modificar el .joblib."
                )
                logger.warning(mensaje)
                print(mensaje)

            # Extraer categorías conocidas de city y favoriteday
            nombres_vars = list(getattr(ohe, "feature_names_in_", ["city", "favoriteday"]))
            for nombre_var, lista_cats in zip(nombres_vars, ohe.categories_):
                if str(nombre_var) in ("city", "favoriteday") and str(nombre_var) not in categorias_conocidas:
                    categorias_conocidas[str(nombre_var)] = [str(cat) for cat in lista_cats]

    # Respaldo explícito de orden de llaves esperado
    categorias_ordenadas = {
        col: categorias_conocidas.get(col, [])
        for col in ("city", "favoriteday")
    }

    # Adjuntar metadatos y registro en memoria sin alterar la firma de retorno
    metadatos["sha256_verificado"] = huella
    metadatos["ajustes_handle_unknown_en_memoria"] = ajustes_registrados
    modelo.metadatos_ = metadatos

    return modelo, categorias_ordenadas
