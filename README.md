# API IA

API FastAPI para análise de imagens e transcrição de áudio, operando completamente offline com modelos locais.

---

## Análise de Imagem

A API expõe duas rotas para imagens:

- **`POST /extrairTextoImagem`** — caminho rápido, para uso em toda requisição. Executa OCR, classifica o Tipo de Imagem (`"documento"` ou `"imagem"`) e extrai CPF, CNPJ e RG quando aplicável.
- **`POST /descreverImagem`** — caminho lento, sob demanda. Gera uma descrição textual detalhada da imagem usando o modelo multimodal **Qwen2.5-VL-3B-Instruct**. Substitui a antiga rota `POST /transcreverImagem`, que não existe mais (retorna 404).

Antes de qualquer outro processamento, **as duas rotas aplicam o Gate de Segurança**: os bytes da imagem são classificados em memória pelo SafetyService (SFW, NSFW ou NSFL) e, caso o conteúdo seja considerado sensível, a imagem nunca é gravada em disco nem processada por OCR ou pelo modelo de descrição. A verificação é feita **server-side, em toda requisição, de forma stateless** — nenhum resultado de classificação é reaproveitado entre chamadas, então cada rota reclassifica a imagem de forma independente, mesmo que o cliente já tenha chamado a outra rota antes.

---

### Dependência de sistema (OCR)

O `POST /extrairTextoImagem` depende do Tesseract para extrair texto das imagens. Instale o pacote e o idioma português antes de iniciar a aplicação:

```bash
sudo apt install tesseract-ocr tesseract-ocr-por
```

O classificador de segurança (`OwenElliott/image-safety-classifier`, variante padrão `s`) **não precisa de instalação manual**: ele é baixado automaticamente pelo `huggingface_hub` na primeira execução e fica no mesmo cache local usado pelo modelo Qwen2.5-VL. Para baixá-lo manualmente com antecedência (por exemplo, para preparar um ambiente offline):

```bash
huggingface-cli download OwenElliott/image-safety-classifier-s image-safety-classifier-s.onnx
```

> Troque o sufixo `-s` pela variante desejada (`xs`, `s`, `m` ou `l`) caso `SAFETY_MODEL_VARIANT` seja alterada.

---

### Variáveis de ambiente

| Variável | Padrão | Efeito |
|---|---|---|
| `SAFETY_THRESHOLD` | `0.5` | Score mínimo (0.0–1.0) para que NSFW/NSFL seja tratado como Conteúdo Sensível. |
| `SAFETY_MODEL_VARIANT` | `s` | Variante do classificador `OwenElliott/image-safety-classifier` carregada no startup. |
| `SAFETY_TIMEOUT_MS` | `5000` | Tempo limite do Gate de Segurança; ultrapassado, a requisição falha com 503 (Fail Closed). |
| `OCR_DOCUMENT_MIN_CHARS` | `40` | Quantidade mínima de Caracteres Alfanuméricos no texto extraído para classificar a imagem como `"documento"` quando nenhum CPF/CNPJ/RG é encontrado. |
| `OCR_LANGUAGE` | `por` | Idioma usado pelo Tesseract no reconhecimento de texto. |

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
| `onnxruntime` | `==1.20.1` | Execução do classificador de segurança (SafetyService) |
| `pytesseract` | `==0.3.13` | Interface Python para o binário do Tesseract (OcrService) |
| `huggingface_hub` | `>=0.26.0` | Download e cache do classificador de segurança |
| `pillow` | `>=10.0.0` | Decodificação e pré-processamento de imagens |
| `numpy` | `>=1.24.0` | Montagem do tensor de entrada do classificador |

---

### Como executar a aplicação

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

A API ficará disponível em `http://localhost:8000`. O modelo é carregado automaticamente no startup — aguarde a mensagem de confirmação no log antes de enviar requisições.

---

### Exemplos de requisição

Envie uma imagem via `multipart/form-data` usando o campo `image` (formatos aceitos: `jpg`, `jpeg`, `png`, `webp`; tamanho máximo: 100 MB):

```bash
curl -X POST http://localhost:8000/extrairTextoImagem \
  -F "image=@/path/to/imagem.jpg"
```

```bash
curl -X POST http://localhost:8000/descreverImagem \
  -F "image=@/path/to/imagem.jpg"
```

---

### Exemplos de resposta

**`/extrairTextoImagem` — imagem segura (HTTP 200)**

```json
{
  "success": true,
  "sensivel": false,
  "tipo": "documento",
  "texto": "REPÚBLICA FEDERATIVA DO BRASIL...",
  "cpf": ["123.456.789-00"],
  "cnpj": [],
  "rg": []
}
```

**`/extrairTextoImagem` — conteúdo sensível (HTTP 200)**

```json
{
  "success": true,
  "sensivel": true,
  "categoria": "nsfw",
  "score": 0.87
}
```

**`/descreverImagem` — imagem segura (HTTP 200)**

```json
{
  "success": true,
  "sensivel": false,
  "descricao": "A imagem mostra uma caixa de papelão marrom com amassados visíveis no lado esquerdo."
}
```

**`/descreverImagem` — conteúdo sensível (HTTP 200)**

```json
{
  "success": true,
  "sensivel": true,
  "categoria": "nsfl",
  "score": 0.93
}
```

**Arquivo inválido (HTTP 400)**

Retornado nas duas rotas quando o campo `image` está ausente, a extensão não é suportada, os bytes não correspondem ao formato declarado, o arquivo está vazio ou ultrapassa 100 MB.

```json
{
  "success": false,
  "error": "Arquivo inválido."
}
```

**Falha do Gate de Segurança (HTTP 503)**

Retornado nas duas rotas quando o SafetyService lança exceção, está indisponível ou excede `SAFETY_TIMEOUT_MS`.

```json
{
  "success": false,
  "sensivel": true,
  "error": "Não foi possível verificar a segurança da imagem. Exibição bloqueada."
}
```

> **Fail Closed:** um 503 sempre vem acompanhado de `"sensivel": true`. Isso significa "bloquear a exibição por não ter sido possível confirmar que a imagem é segura" — nunca trate esse caso como se a imagem fosse segura.

---

> `POST /transcreverImagem` foi removida e substituída por `POST /descreverImagem` (chamadas à rota antiga retornam HTTP 404).
