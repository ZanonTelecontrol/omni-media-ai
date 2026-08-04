# API IA

API FastAPI para análise de imagens e transcrição de áudio, operando completamente offline com modelos locais.

---

## Análise de Imagem

A rota `POST /transcreverImagem` recebe uma imagem e retorna uma descrição textual detalhada em português brasileiro, gerada pelo modelo multimodal **Qwen2.5-VL-3B-Instruct** rodando localmente.

---

### Como baixar o modelo

O modelo pode ser baixado via `huggingface-cli` (recomendado) ou diretamente pelo Python com `transformers`.

**Opção 1 — huggingface-cli:**

```bash
pip install huggingface_hub
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ./models/Qwen2.5-VL-3B-Instruct
```

**Opção 2 — Python com `transformers`:**

```python
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct"
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
```

> A variante 3B-Instruct exige aproximadamente 8 GB de VRAM. Para hardware com mais recursos, considere a variante 7B (`Qwen/Qwen2.5-VL-7B-Instruct`), que requer cerca de 16 GB.

---

### Dependências necessárias

Instale as dependências do projeto com:

```bash
pip install -r requirements.txt
```

Os pacotes exigidos pela feature de análise de imagem são:

| Pacote | Versão mínima | Finalidade |
|---|---|---|
| `transformers` | `>=4.49.0` | Carregamento do modelo Qwen2.5-VL |
| `torch` | `>=2.2.0` | Backend de inferência (CPU/GPU) |
| `qwen-vl-utils` | `>=0.0.8` | Pré-processamento de imagens para o modelo |
| `bitsandbytes` | `>=0.43.0` | Quantização 4-bit/8-bit para reduzir uso de memória |

---

### Como executar a aplicação

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

A API ficará disponível em `http://localhost:8000`. O modelo é carregado automaticamente no startup — aguarde a mensagem de confirmação no log antes de enviar requisições.

---

### Exemplo de requisição

Envie uma imagem via `multipart/form-data` usando o campo `image`:

```bash
curl -X POST http://localhost:8000/transcreverImagem \
  -F "image=@/path/to/imagem.jpg"
```

Formatos de imagem aceitos: `jpg`, `jpeg`, `png`, `webp` (tamanho máximo: 100 MB).

---

### Exemplos de resposta

**Sucesso — HTTP 200**

```json
{
  "success": true,
  "description": "A imagem mostra uma caixa de papelão marrom com amassados visíveis no lado esquerdo. Não há pessoas ou textos legíveis identificados."
}
```

**Erro de validação — HTTP 400**

Retornado quando o campo `image` está ausente, a extensão não é suportada, os bytes do arquivo não correspondem ao formato declarado, o arquivo está vazio ou ultrapassa 100 MB.

```json
{
  "success": false,
  "error": "Arquivo inválido."
}
```

**Erro interno — HTTP 500**

Retornado quando ocorre uma exceção durante a inferência do modelo.

```json
{
  "success": false,
  "error": "Erro ao analisar a imagem."
}
```
