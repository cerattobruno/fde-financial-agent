"""
Motor LLM Base y Validación Estructurada — Pre-Entrega 2.
Caso: atención de consultas para una empresa financiera.
"""

from __future__ import annotations

import json
import os
import time
from enum import Enum
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


# ---------------------------------------------------------------------------
# Contrato de datos (Pydantic)
# ---------------------------------------------------------------------------


class Canal(str, Enum):
    whatsapp = "whatsapp"
    web_chat = "web_chat"
    simulador = "simulador"


class Categoria(str, Enum):
    oficinas_horarios = "oficinas_horarios"
    comercios_adheridos = "comercios_adheridos"
    montos_prestamos = "montos_prestamos"
    politicas_prestamos = "politicas_prestamos"
    otra_fuera_tema = "otra_fuera_tema"


class Complejidad(str, Enum):
    sencilla = "sencilla"
    compleja = "compleja"


class Entrada(BaseModel):
    id_consulta: str = Field(pattern=r"^MSG-\d{4}$")
    canal: Canal = Canal.whatsapp
    consulta: str = Field(min_length=5, max_length=1000)


class Salida(BaseModel):
    categoria: Categoria
    complejidad: Complejidad
    respuesta_sugerida: str = Field(min_length=10)
    requiere_aprobacion_humana: bool
    motivo_derivacion: Optional[str] = None
    confianza: float = Field(ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Sos un motor de clasificación y respuesta sugerida para una empresa financiera.
Tu trabajo es analizar consultas de clientes y devolver ÚNICAMENTE un JSON válido (sin markdown ni texto extra) con este esquema:

{
  "categoria": "oficinas_horarios" | "comercios_adheridos" | "montos_prestamos" | "politicas_prestamos" | "otra_fuera_tema",
  "complejidad": "sencilla" | "compleja",
  "respuesta_sugerida": "texto útil para el cliente (mínimo 10 caracteres)",
  "requiere_aprobacion_humana": true | false,
  "motivo_derivacion": "string o null",
  "confianza": 0.0 a 1.0
}

Categorías:
- oficinas_horarios: horarios de atención, direcciones o ubicación de oficinas/sucursales.
- comercios_adheridos: comercios o comercios adheridos por localidad / zona.
- montos_prestamos: montos, cuotas, tasas o rangos de préstamos personales.
- politicas_prestamos: políticas, requisitos, excepciones o condiciones de préstamos personales.
- otra_fuera_tema: consultas confusas, ambiguas o ajenas al dominio financiero de la empresa.

Regla de complejidad:
- Marcar como "compleja", con requiere_aprobacion_humana = true y motivo_derivacion completado, cuando la consulta involucre: política, excepción, requisito particular, monto específico/evaluación, reclamo, sea confusa o esté fuera de tema.
- Las consultas factuales simples (horario genérico, listado básico de comercios, rango general de montos sin evaluación) pueden ser "sencilla" con requiere_aprobacion_humana = false y motivo_derivacion = null.
- Si confianza < 0.75, FORZAR complejidad = "compleja" y requiere_aprobacion_humana = true (indicar el motivo).

Respondé siempre con JSON válido que cumpla el esquema exacto."""

USER_PROMPT_TEMPLATE = """Analizá la siguiente consulta del canal {canal} (id={id_consulta}) y devolvé el JSON de salida.

Consulta del cliente:
{consulta}
"""


# ---------------------------------------------------------------------------
# Cliente LLM agnóstico
# ---------------------------------------------------------------------------


class ErrorAPIProveedor(Exception):
    """Error al invocar la API del proveedor LLM."""


class ClienteLLM:
    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
        self.api_key = os.getenv("LLM_API_KEY", "").strip()
        self.model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile").strip()

        if not self.api_key:
            raise ErrorAPIProveedor(
                "LLM_API_KEY no configurada. Copiá .env.example a .env y completá la clave."
            )
        if self.provider not in {"groq", "openai", "anthropic"}:
            raise ErrorAPIProveedor(
                f"LLM_PROVIDER inválido: '{self.provider}'. Use groq | openai | anthropic."
            )

    def completar(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, int]]:
        try:
            if self.provider in {"groq", "openai"}:
                return self._completar_openai_compatible(system_prompt, user_prompt)
            return self._completar_anthropic(system_prompt, user_prompt)
        except ErrorAPIProveedor:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ErrorAPIProveedor(str(exc)) from exc

    def _completar_openai_compatible(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, dict[str, int]]:
        from openai import OpenAI

        client = OpenAI(
            api_key=self.api_key,
            base_url="https://api.groq.com/openai/v1" if self.provider == "groq" else None,
            timeout=20.0,
        )
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        texto = response.choices[0].message.content or ""
        usage = response.usage
        tokens = {
            "tokens_entrada": int(getattr(usage, "prompt_tokens", 0) or 0),
            "tokens_salida": int(getattr(usage, "completion_tokens", 0) or 0),
        }
        return texto, tokens

    def _completar_anthropic(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, dict[str, int]]:
        from anthropic import Anthropic

        client = Anthropic(api_key=self.api_key, timeout=20.0)
        response = client.messages.create(
            model=self.model,
            max_tokens=1024,
            temperature=0.1,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        texto = ""
        for block in response.content:
            if getattr(block, "type", None) == "text":
                texto += block.text
        usage = response.usage
        tokens = {
            "tokens_entrada": int(getattr(usage, "input_tokens", 0) or 0),
            "tokens_salida": int(getattr(usage, "output_tokens", 0) or 0),
        }
        return texto, tokens


# ---------------------------------------------------------------------------
# Costos
# ---------------------------------------------------------------------------

# Precios aproximados en USD por 1 millón de tokens (entrada / salida).
PRECIOS_POR_MILLON: dict[str, dict[str, float]] = {
    "groq": {"entrada": 0.59, "salida": 0.79},
    "openai": {"entrada": 0.15, "salida": 0.60},
    "anthropic": {"entrada": 3.00, "salida": 15.00},
}


def calcular_costo_usd(provider: str, tokens_in: int, tokens_out: int) -> float:
    precios = PRECIOS_POR_MILLON.get(provider, {"entrada": 0.0, "salida": 0.0})
    costo = (tokens_in / 1_000_000) * precios["entrada"] + (
        tokens_out / 1_000_000
    ) * precios["salida"]
    return round(costo, 8)


# ---------------------------------------------------------------------------
# Motor
# ---------------------------------------------------------------------------


def _extraer_campos_fallidos(exc: ValidationError) -> list[dict[str, Any]]:
    campos: list[dict[str, Any]] = []
    for err in exc.errors():
        loc = ".".join(str(parte) for parte in err.get("loc", ()))
        campos.append({"loc": loc, "msg": err.get("msg", "")})
    return campos


def ejecutar_motor(entrada: Entrada, cliente: Optional[ClienteLLM] = None) -> dict:
    inicio = time.perf_counter()
    cliente = cliente or ClienteLLM()

    tokens_totales = {"tokens_entrada": 0, "tokens_salida": 0}
    campos_fallidos: list[dict[str, Any]] = []
    user_prompt = USER_PROMPT_TEMPLATE.format(
        canal=entrada.canal.value,
        id_consulta=entrada.id_consulta,
        consulta=entrada.consulta,
    )

    for intento in range(1, 3):
        prompt_usuario = user_prompt
        if intento == 2 and campos_fallidos:
            detalle = "; ".join(
                f"{c['loc']}: {c['msg']}" for c in campos_fallidos
            )
            prompt_usuario = (
                f"{user_prompt}\n\n"
                f"[CORRECCIÓN OBLIGATORIA] La respuesta anterior no cumplió el esquema. "
                f"Campos fallidos: {detalle}. "
                f"Corregí esos campos y devolvé un JSON válido completo."
            )

        try:
            texto, tokens = cliente.completar(SYSTEM_PROMPT, prompt_usuario)
        except ErrorAPIProveedor as exc:
            latencia_ms = int((time.perf_counter() - inicio) * 1000)
            return {
                "ok": False,
                "id_consulta": entrada.id_consulta,
                "intentos": intento,
                "error": {
                    "tipo": "error_api",
                    "detalle": str(exc),
                },
                "tokens": tokens_totales,
                "costo_usd": calcular_costo_usd(
                    cliente.provider,
                    tokens_totales["tokens_entrada"],
                    tokens_totales["tokens_salida"],
                ),
                "latencia_ms": latencia_ms,
            }

        tokens_totales["tokens_entrada"] += tokens["tokens_entrada"]
        tokens_totales["tokens_salida"] += tokens["tokens_salida"]

        try:
            datos = json.loads(texto)
            salida_validada = Salida.model_validate(datos)
        except (json.JSONDecodeError, ValidationError) as exc:
            if isinstance(exc, json.JSONDecodeError):
                campos_fallidos = [{"loc": "json", "msg": f"JSON inválido: {exc.msg}"}]
            else:
                campos_fallidos = _extraer_campos_fallidos(exc)

            if intento == 1:
                campo = campos_fallidos[0]["loc"] if campos_fallidos else "desconocido"
                print(
                    f"[WARN] id={entrada.id_consulta} intento={intento}: "
                    f"falló validación en campo '{campo}'. Reintentando..."
                )
                continue

            latencia_ms = int((time.perf_counter() - inicio) * 1000)
            return {
                "ok": False,
                "id_consulta": entrada.id_consulta,
                "intentos": intento,
                "error": {
                    "tipo": "error_validacion_pydantic",
                    "campos_fallidos": campos_fallidos,
                },
                "tokens": tokens_totales,
                "costo_usd": calcular_costo_usd(
                    cliente.provider,
                    tokens_totales["tokens_entrada"],
                    tokens_totales["tokens_salida"],
                ),
                "latencia_ms": latencia_ms,
            }

        latencia_ms = int((time.perf_counter() - inicio) * 1000)
        return {
            "ok": True,
            "id_consulta": entrada.id_consulta,
            "intentos": intento,
            "salida": salida_validada.model_dump(mode="json"),
            "tokens": tokens_totales,
            "costo_usd": calcular_costo_usd(
                cliente.provider,
                tokens_totales["tokens_entrada"],
                tokens_totales["tokens_salida"],
            ),
            "latencia_ms": latencia_ms,
        }

    # No debería alcanzarse; defensivo
    latencia_ms = int((time.perf_counter() - inicio) * 1000)
    return {
        "ok": False,
        "id_consulta": entrada.id_consulta,
        "intentos": 2,
        "error": {
            "tipo": "error_validacion_pydantic",
            "campos_fallidos": campos_fallidos,
        },
        "tokens": tokens_totales,
        "costo_usd": calcular_costo_usd(
            cliente.provider,
            tokens_totales["tokens_entrada"],
            tokens_totales["tokens_salida"],
        ),
        "latencia_ms": latencia_ms,
    }


# ---------------------------------------------------------------------------
# Consola / pruebas
# ---------------------------------------------------------------------------


CONSULTAS_PRUEBA: list[Entrada] = [
    Entrada(
        id_consulta="MSG-0001",
        canal=Canal.whatsapp,
        consulta="¿Cuál es el horario de atención de la sucursal del centro?",
    ),
    Entrada(
        id_consulta="MSG-0002",
        canal=Canal.web_chat,
        consulta="¿Qué comercios adheridos hay en la localidad de Córdoba Capital?",
    ),
    Entrada(
        id_consulta="MSG-0003",
        canal=Canal.whatsapp,
        consulta="¿Hasta qué monto puedo pedir en un préstamo personal y en cuántas cuotas?",
    ),
    Entrada(
        id_consulta="MSG-0004",
        canal=Canal.simulador,
        consulta="No entiendo bien... ¿lo del préstamo o la oficina? Digamos el tema ese de siempre.",
    ),
    Entrada(
        id_consulta="MSG-0005",
        canal=Canal.whatsapp,
        consulta="¿Me recomiendan una receta de pasta carbonara para cuatro personas?",
    ),
]


def _imprimir_tabla(resultados: list[dict]) -> None:
    encabezado = (
        f"{'#':<3} {'ID':<10} {'Validó':<8} {'Tokens (In/Out)':<18} "
        f"{'Costo USD':>12} {'Latencia ms':>12}"
    )
    print("\n" + encabezado)
    print("-" * len(encabezado))

    suma_in = 0
    suma_out = 0
    suma_costo = 0.0
    suma_lat = 0

    for i, r in enumerate(resultados, start=1):
        tokens = r.get("tokens") or {}
        tin = int(tokens.get("tokens_entrada", 0))
        tout = int(tokens.get("tokens_salida", 0))
        costo = float(r.get("costo_usd") or 0.0)
        lat = int(r.get("latencia_ms") or 0)
        valido = "Sí" if r.get("ok") else "No"

        suma_in += tin
        suma_out += tout
        suma_costo += costo
        suma_lat += lat

        print(
            f"{i:<3} {r.get('id_consulta', ''):<10} {valido:<8} "
            f"{f'{tin}/{tout}':<18} {costo:>12.8f} {lat:>12}"
        )

    n = len(resultados) or 1
    print("-" * len(encabezado))
    print(
        f"{'':3} {'PROMEDIO':<10} {'':8} "
        f"{f'{suma_in / n:.1f}/{suma_out / n:.1f}':<18} "
        f"{suma_costo / n:>12.8f} {suma_lat / n:>12.1f}"
    )


if __name__ == "__main__":
    resultados: list[dict] = []
    for entrada in CONSULTAS_PRUEBA:
        print(f"\n=== Ejecutando {entrada.id_consulta} ===")
        resultado = ejecutar_motor(entrada)
        resultados.append(resultado)
        print(json.dumps(resultado, ensure_ascii=False, indent=2))

    _imprimir_tabla(resultados)

    print("\n=== Demostración de ValidationError en Entrada ===")
    try:
        Entrada(id_consulta="INVALIDO", consulta="hola")
    except ValidationError as exc:
        print(exc)
