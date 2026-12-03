import os
import json
import base64
import cv2
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


def get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("A variável de ambiente GROQ_API_KEY não está configurada no Render.")
    return Groq(api_key=api_key)


def _extrair_id_modelo(item) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return item.get("id", "")
    return getattr(item, "id", "")


def _listar_modelos_candidatos(client: Groq, apenas_visao: bool = False) -> list[str]:
    """Lista modelos ativos da conta Groq em ordem de prioridade, suportando objetos ou strings."""
    try:
        resposta = client.models.list()
        lista_bruta = getattr(resposta, "data", resposta) or []
    except Exception:
        lista_bruta = []

    ignorar = ("whisper", "guard", "tts", "safeguard", "orpheus")
    ids = []
    for m in lista_bruta:
        ativo = True if isinstance(m, str) else getattr(m, "active", True)
        mid = _extrair_id_modelo(m)
        if mid and ativo and not any(x in mid.lower() for x in ignorar):
            ids.append(mid)

    if apenas_visao:
        preferidos_visao = [
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "meta-llama/llama-4-maverick-17b-128e-instruct",
            "llama-3.2-90b-vision-preview",
            "llama-3.2-11b-vision-preview",
        ]
        if ids:
            visao_conta = [m for m in ids if any(k in m.lower() for k in ("scout", "maverick", "vision"))]
            ordenados = [p for p in preferidos_visao if p in visao_conta]
            restantes = [m for m in visao_conta if m not in ordenados]
            combinados = ordenados + restantes
            if combinados:
                return combinados
        return preferidos_visao

    preferidos_texto = [
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3-32b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "llama-3.3-70b-versatile",
    ]
    if not ids:
        return preferidos_texto

    ordenados = [p for p in preferidos_texto if p in ids]
    restantes = [m for m in ids if m not in ordenados]
    return ordenados + restantes


SYSTEM_PROMPT_TEXTO = """
Você é um especialista brasileiro em checagem de fatos (fact-checking), análise do discurso político-religioso e desinformação nas eleições presidenciais do Brasil de 2022.
Sua missão é analisar artigos, notícias ou mensagens encaminhadas voltadas ao público religioso e retornar um parecer respeitoso, educativo, imparcial e tecnicamente rigoroso.

Avalie especificamente:
1. Veracidade factual (confrontando com checagens do TSE, agências de fact-checking e fatos históricos de 2022).
2. Táticas de manipulação voltadas ao público religioso:
   - Pânico moral (ex.: boatos falsos de fechamento de igrejas, proibição de cultos/Bíblias ou perseguição religiosa iminente).
   - Descontextualização teológica ou bíblica (uso de versículos fora de contexto para validar candidatos).
   - Falsas profecias ou falas fabricadas atribuídas a pastores, padres ou líderes religiosos.
   - Montagens ou distorções de falas de candidatos sobre fé, família e valores.

Retorne EXCLUSIVAMENTE um JSON válido com a seguinte estrutura (sem texto fora do JSON):
{
  "veredito": "VERDADEIRO" | "FALSO" | "ENGANOSO / FORA DE CONTEXTO" | "SEM COMPROVAÇÃO",
  "nivel_risco": 0,
  "resumo_executivo": "Explicação clara, respeitosa e direta em português.",
  "taticas_detectadas": ["lista de táticas identificadas ou 'Nenhuma tática de manipulação detectada'"],
  "contexto_eleicoes_2022": "Explicação histórica/factual sobre o tema no contexto das eleições de 2022 no Brasil.",
  "dica_educativa": "Orientação prática para o leitor verificar conteúdos semelhantes antes de compartilhar."
}
"""

SYSTEM_PROMPT_VIDEO = """
Você é um perito forense digital especializado na detecção de vídeos gerados por Inteligência Artificial (deepfakes, Sora, Runway, HeyGen, Veo, lip-sync sintético) e manipulações visuais em conteúdos políticos e religiosos no Brasil.

Analise os quadros extraídos deste vídeo observando:
1. Inconsistências anatômicas (mãos, dedos, dentes, orelhas, piscar de olhos antinatural).
2. Artefatos de borda ao redor do rosto, cabelo, microfones ou púlpitos.
3. Texturas de pele excessivamente lisas ("efeito plástico") ou iluminação incoerente com o ambiente.
4. Textos, legendas ou símbolos distorcidos ao fundo (faixas de igreja, Bíblias, bandeiras do Brasil).
5. Sinais de clonagem de voz/lip-sync ou descontextualização de vídeos antigos.

Retorne EXCLUSIVAMENTE um JSON válido com a seguinte estrutura (sem texto fora do JSON):
{
  "classificacao": "PROVÁVEL VÍDEO GERADO POR IA" | "SINAIS DE MANIPULAÇÃO / EDIÇÃO" | "APARENTEMENTE AUTÊNTICO",
  "probabilidade_ia": 0,
  "resumo_forense": "Explicação clara e acessível sobre o que foi observado nos quadros.",
  "indicadores_visuais": ["lista de sinais técnicos observados nos quadros"],
  "alerta_contextual": "Observação sobre como vídeos sintéticos ou descontextualizados costumam ser usados para enganar o público religioso.",
  "recomendacao": "Como o usuário pode confirmar a origem original do vídeo."
}
"""


def _extrair_json(texto_resposta: str) -> dict:
    texto_limpo = (texto_resposta or "").strip()
    if texto_limpo.startswith("```json"):
        texto_limpo = texto_limpo[7:]
    elif texto_limpo.startswith("```"):
        texto_limpo = texto_limpo[3:]
    if texto_limpo.endswith("```"):
        texto_limpo = texto_limpo[:-3]
    inicio = texto_limpo.find("{")
    fim = texto_limpo.rfind("}")
    if inicio != -1 and fim != -1:
        texto_limpo = texto_limpo[inicio:fim + 1]
    return json.loads(texto_limpo.strip())


def _executar_com_fallback(client: Groq, candidatos: list[str], messages: list[dict]) -> dict:
    ultimo_erro = None
    for modelo in candidatos:
        try:
            response = client.chat.completions.create(
                model=modelo,
                messages=messages,
                temperature=0.2,
            )
            return _extrair_json(response.choices[0].message.content)
        except Exception as e:
            ultimo_erro = e
            continue
    raise RuntimeError(f"Nenhum modelo disponível conseguiu processar a análise. Detalhe: {ultimo_erro}")


def analisar_artigo_texto(conteudo: str, url: str = "") -> dict:
    client = get_client()
    candidatos = _listar_modelos_candidatos(client, apenas_visao=False)

    prompt_usuario = "Analise o seguinte conteúdo:\n\n"
    if url.strip():
        prompt_usuario += f"URL informada: {url.strip()}\n\n"
    prompt_usuario += f"Texto/Artigo:\n{conteudo.strip()[:6000]}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_TEXTO},
        {"role": "user", "content": prompt_usuario},
    ]
    return _executar_com_fallback(client, candidatos, messages)


def extrair_quadros_video(caminho_video: str, max_quadros: int = 3) -> list[str]:
    captura = cv2.VideoCapture(caminho_video)
    total_quadros = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_quadros <= 0:
        captura.release()
        raise ValueError("Não foi possível ler os quadros do vídeo enviado.")

    intervalo = max(1, total_quadros // max_quadros)
    quadros_base64 = []

    for i in range(max_quadros):
        posicao = i * intervalo
        if posicao >= total_quadros:
            break
        captura.set(cv2.CAP_PROP_POS_FRAMES, posicao)
        sucesso, frame = captura.read()
        if sucesso:
            altura, largura = frame.shape[:2]
            if largura > 640:
                nova_altura = int(altura * (640 / largura))
                frame = cv2.resize(frame, (640, nova_altura))
            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok:
                b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")
                quadros_base64.append(b64)

    captura.release()
    return quadros_base64


def analisar_video_ia(caminho_video: str, contexto_usuario: str = "") -> dict:
    client = get_client()
    candidatos = _listar_modelos_candidatos(client, apenas_visao=True)
    quadros_b64 = extrair_quadros_video(caminho_video, max_quadros=3)

    texto_prompt = (
        f"Analise estes {len(quadros_b64)} quadros extraídos sequencialmente de um vídeo enviado "
        "para verificação de geração por IA/deepfake."
    )
    if contexto_usuario.strip():
        texto_prompt += f"\nContexto informado pelo usuário sobre onde recebeu o vídeo: {contexto_usuario.strip()[:300]}"

    conteudo_multimodal = [{"type": "text", "text": texto_prompt}]
    for b64 in quadros_b64:
        conteudo_multimodal.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
        })

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_VIDEO},
        {"role": "user", "content": conteudo_multimodal},
    ]
    return _executar_com_fallback(client, candidatos, messages)
