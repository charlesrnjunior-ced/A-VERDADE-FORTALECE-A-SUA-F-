import os
import json
import base64
import cv2
import numpy as np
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


def _listar_modelos_ativos(client: Groq) -> list[str]:
    try:
        resposta = client.models.list()
        lista_bruta = getattr(resposta, "data", resposta) or []
    except Exception:
        lista_bruta = []

    ignorar = ("whisper", "guard", "tts", "safeguard", "orpheus", "3.2-11b-vision", "3.2-90b-vision")
    ids = []
    for m in lista_bruta:
        ativo = True if isinstance(m, str) else getattr(m, "active", True)
        mid = _extrair_id_modelo(m)
        if mid and ativo and not any(x in mid.lower() for x in ignorar):
            ids.append(mid)
    return ids


def _listar_modelos_texto(client: Groq) -> list[str]:
    ids = _listar_modelos_ativos(client)
    preferidos = [
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3-32b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "llama-3.3-70b-versatile",
    ]
    if not ids:
        return preferidos
    ordenados = [p for p in preferidos if p in ids]
    restantes = [m for m in ids if m not in ordenados]
    return ordenados + restantes


def _listar_modelos_visao(client: Groq) -> list[str]:
    ids = _listar_modelos_ativos(client)
    candidatos = [
        m for m in ids
        if any(k in m.lower() for k in ("scout", "maverick", "vision", "llama-4"))
    ]
    return candidatos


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

Analise os quadros (organizados em grade 2x2) ou as métricas forenses extraídas deste vídeo observando:
1. Inconsistências anatômicas (mãos, dedos, dentes, orelhas, piscar de olhos antinatural).
2. Artefatos de borda ao redor do rosto, cabelo, microfones ou púlpitos.
3. Texturas de pele excessivamente lisas ("efeito plástico") ou iluminação incoerente com o ambiente.
4. Textos, legendas ou símbolos distorcidos ao fundo (faixas de igreja, Bíblias, bandeiras do Brasil).
5. Sinais de clonagem de voz/lip-sync ou descontextualização de vídeos antigos.

Retorne EXCLUSIVAMENTE um JSON válido com a seguinte estrutura (sem texto fora do JSON):
{
  "classificacao": "PROVÁVEL VÍDEO GERADO POR IA" | "SINAIS DE MANIPULAÇÃO / EDIÇÃO" | "APARENTEMENTE AUTÊNTICO",
  "probabilidade_ia": 0,
  "resumo_forense": "Explicação clara e acessível sobre o que foi observado no vídeo.",
  "indicadores_visuais": ["lista de sinais técnicos observados"],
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
    raise RuntimeError(f"Falha nos modelos testados. Detalhe: {ultimo_erro}")


def analisar_artigo_texto(conteudo: str, url: str = "") -> dict:
    client = get_client()
    candidatos = _listar_modelos_texto(client)

    prompt_usuario = "Analise o seguinte conteúdo:\n\n"
    if url.strip():
        prompt_usuario += f"URL informada: {url.strip()}\n\n"
    prompt_usuario += f"Texto/Artigo:\n{conteudo.strip()[:6000]}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_TEXTO},
        {"role": "user", "content": prompt_usuario},
    ]
    return _executar_com_fallback(client, candidatos, messages)


def _inspecionar_video_opencv(caminho_video: str) -> tuple[str, dict]:
    """Extrai 4 quadros, monta uma única grade 2x2 em base64 e calcula métricas forenses locais."""
    captura = cv2.VideoCapture(caminho_video)
    total_quadros = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(captura.get(cv2.CAP_PROP_FPS) or 0.0)
    largura_orig = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura_orig = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_quadros <= 0:
        captura.release()
        raise ValueError("Não foi possível ler os quadros do vídeo enviado.")

    max_quadros = 4
    intervalo = max(1, total_quadros // max_quadros)
    frames_reduzidos = []
    nitidez_lista = []
    diferencas_lista = []
    frame_anterior_gray = None

    for i in range(max_quadros):
        posicao = min(total_quadros - 1, i * intervalo)
        captura.set(cv2.CAP_PROP_POS_FRAMES, posicao)
        sucesso, frame = captura.read()
        if sucesso:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            nitidez = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            nitidez_lista.append(round(nitidez, 2))

            if frame_anterior_gray is not None and frame_anterior_gray.shape == gray.shape:
                diff = float(np.mean(cv2.absdiff(frame_anterior_gray, gray)))
                diferencas_lista.append(round(diff, 2))
            frame_anterior_gray = gray

            frame_padrao = cv2.resize(frame, (480, 270))
            frames_reduzidos.append(frame_padrao)

    captura.release()

    if not frames_reduzidos:
        raise ValueError("Falha ao extrair imagens do vídeo.")

    while len(frames_reduzidos) < 4:
        frames_reduzidos.append(frames_reduzidos[-1].copy())

    linha_superior = np.hstack((frames_reduzidos[0], frames_reduzidos[1]))
    linha_inferior = np.hstack((frames_reduzidos[2], frames_reduzidos[3]))
    grade_2x2 = np.vstack((linha_superior, linha_inferior))

    ok, buffer = cv2.imencode(".jpg", grade_2x2, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise ValueError("Erro ao codificar grade de quadros do vídeo.")

    grade_b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")
    duracao_seg = round(total_quadros / fps, 1) if fps > 0 else 0

    metricas = {
        "resolucao": f"{largura_orig}x{altura_orig}",
        "fps": round(fps, 1),
        "duracao_segundos": duracao_seg,
        "total_quadros": total_quadros,
        "nitidez_por_quadro": nitidez_lista,
        "variacao_temporal_entre_quadros": diferencas_lista,
    }
    return grade_b64, metricas


def analisar_video_ia(caminho_video: str, contexto_usuario: str = "") -> dict:
    client = get_client()
    grade_b64, metricas = _inspecionar_video_opencv(caminho_video)

    texto_prompt = (
        "Analise esta grade 2x2 contendo 4 quadros sequenciais de um vídeo para verificar sinais de geração por IA ou edição.\n"
        f"Metadados técnicos extraídos: {json.dumps(metricas, ensure_ascii=False)}"
    )
    if contexto_usuario.strip():
        texto_prompt += f"\nContexto informado pelo usuário: {contexto_usuario.strip()[:300]}"

    # 1ª tentativa: modelos multimodais de visão ativos na conta
    modelos_visao = _listar_modelos_visao(client)
    if modelos_visao:
        conteudo_multimodal = [
            {"type": "text", "text": texto_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{grade_b64}"}},
        ]
        messages_visao = [
            {"role": "system", "content": SYSTEM_PROMPT_VIDEO},
            {"role": "user", "content": conteudo_multimodal},
        ]
        try:
            return _executar_com_fallback(client, modelos_visao, messages_visao)
        except Exception:
            pass

    # 2ª tentativa (fallback garantido): análise baseada nas métricas forenses + contexto via modelo de texto
    modelos_texto = _listar_modelos_texto(client)
    prompt_fallback = (
        "Não foi possível inspecionar os pixels diretamente via modelo de visão, mas a perícia técnica local "
        "extraiu os seguintes metadados e métricas forenses dos quadros do vídeo:\n"
        f"{json.dumps(metricas, ensure_ascii=False, indent=2)}\n"
        f"Contexto informado pelo usuário: {contexto_usuario.strip() or 'Não informado'}\n\n"
        "Com base nesses parâmetros técnicos (resolução, taxa de quadros, suavização excessiva/nitidez e variação temporal) "
        "e no contexto informado, gere o parecer educativo e técnico no formato JSON exigido."
    )
    messages_texto = [
        {"role": "system", "content": SYSTEM_PROMPT_VIDEO},
        {"role": "user", "content": prompt_fallback},
    ]
    return _executar_com_fallback(client, modelos_texto, messages_texto)
