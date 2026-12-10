# Motor LLM Base y Validación Estructurada

Pre-Entrega 2: motor de clasificación y respuesta sugerida para consultas de una empresa financiera (horarios/direcciones de oficinas, comercios adheridos, montos y políticas de préstamos personales). Desacoplado del canal y ejecutable por consola.

## Requisitos

- Python 3.10+
- API key de un proveedor LLM (Groq, OpenAI o Anthropic)

## Instalación

```bash
git clone <url-del-repositorio>
cd fde-financial-agent

python -m venv .venv          # macOS: python3 -m venv .venv
source .venv/bin/activate     

pip install -r requirements.txt

cp .env.example .env
```

## Configuración (`.env`)

Editá `.env` y definí:

| Variable | Descripción |
|----------|-------------|
| `LLM_PROVIDER` | `groq`, `openai` o `anthropic` |
| `LLM_API_KEY` | Tu API key del proveedor |
| `LLM_MODEL` | Modelo a usar |

Ejemplo con Groq:

```env
LLM_PROVIDER=groq
LLM_API_KEY=tu_api_key_aqui
LLM_MODEL=openai/gpt-oss-120b
```

## Ejecución

```bash
python src/motor.py
```

Se ejecutan 5 consultas de prueba (`MSG-0001` a `MSG-0005`), se imprime el JSON de cada resultado, una tabla resumen con tokens/costo/latencia y una demostración de error de validación Pydantic.
