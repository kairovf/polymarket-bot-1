"""
Interface para sinais baseados em LLM/Notícias.

Módulo desacoplado que define a interface para integrar análise
de notícias, posts de X/Twitter, e outros textos com LLMs.

O LLM é AUXILIAR – a lógica principal de decisão não depende dele.

Pontos de integração:
1. NewsSignalProvider: interface para receber texto e retornar features/sinais
2. LLMClient: stub para chamadas ao LLM (OpenAI, Anthropic, local)
3. Integração com FeatureEngine: features de sentimento alimentam estratégias

Exemplo de uso futuro:
    provider = NewsSignalProvider(llm_client=OpenAIClient(api_key="..."))
    sentiment = await provider.analyze("Trump wins Iowa caucus")
    # sentiment.score = 0.8, sentiment.relevant_markets = ["election-2024"]
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional, Protocol

from core.types import Signal, SignalType, MarketState

logger = logging.getLogger(__name__)


# ── Tipos de Sentimento ──────────────────────────────────────────


@dataclass
class SentimentResult:
    """Resultado da análise de sentimento de um texto."""

    text_snippet: str                      # Trecho do texto analisado
    score: float = 0.0                     # -1 (bearish) a +1 (bullish)
    confidence: float = 0.0                # 0-1
    relevant_markets: list[str] = field(default_factory=list)  # market_ids
    keywords: list[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    source: str = ""                       # "twitter", "news", "reddit"
    raw_response: dict = field(default_factory=dict)


@dataclass
class NewsEvent:
    """Evento de notícia capturado."""

    title: str
    content: str
    source: str
    url: str = ""
    published_at: Optional[datetime] = None
    category: str = ""


# ── Interface do LLM Client ─────────────────────────────────────


class LLMClient(Protocol):
    """Protocol para clientes de LLM (OpenAI, Anthropic, etc.)."""

    async def complete(
        self, prompt: str, max_tokens: int = 500, temperature: float = 0.3
    ) -> str:
        """Envia prompt e retorna resposta."""
        ...


class StubLLMClient:
    """
    Cliente LLM stub para desenvolvimento e testes.

    Retorna respostas neutras. Substitua por implementação real.
    """

    async def complete(
        self, prompt: str, max_tokens: int = 500, temperature: float = 0.3
    ) -> str:
        logger.debug("StubLLMClient chamado (sem implementação real)")
        return '{"score": 0.0, "confidence": 0.0, "keywords": []}'


# ── Exemplo de implementação OpenAI (esqueleto) ─────────────────


class OpenAIClientExample:
    """
    Exemplo de como implementar um LLMClient com OpenAI.

    NÃO usado em produção – apenas referência.
    Requer: pip install openai

    Uso:
        client = OpenAIClientExample(api_key="sk-...")
        response = await client.complete("Analyze this news...")
    """

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model = model
        # import openai
        # self._client = openai.AsyncOpenAI(api_key=api_key)

    async def complete(
        self, prompt: str, max_tokens: int = 500, temperature: float = 0.3
    ) -> str:
        # Implementação real:
        # response = await self._client.chat.completions.create(
        #     model=self.model,
        #     messages=[{"role": "user", "content": prompt}],
        #     max_tokens=max_tokens,
        #     temperature=temperature,
        # )
        # return response.choices[0].message.content
        raise NotImplementedError("Substitua por implementação real")


# ── News Signal Provider ─────────────────────────────────────────

ANALYSIS_PROMPT_TEMPLATE = """
You are a prediction market analyst. Analyze the following news text
and estimate how it affects prediction markets.

Text: {text}

Respond in JSON format:
{{
  "score": <float -1 to 1, where 1=very bullish for YES, -1=very bearish>,
  "confidence": <float 0 to 1>,
  "keywords": [<relevant keywords>],
  "affected_topics": [<topics this might affect, e.g. "US election", "crypto">],
  "reasoning": "<brief explanation>"
}}
"""


class NewsSignalProvider:
    """
    Provedor de sinais baseados em notícias via LLM.

    Fluxo:
    1. Recebe texto de notícia
    2. Envia para LLM com prompt estruturado
    3. Parseia resposta em SentimentResult
    4. Pode gerar features para alimentar outras estratégias

    Integração com o sistema:
    - Não gera ordens diretamente
    - Fornece features de sentimento para FeatureEngine
    - Pode ajustar confiança de sinais de outras estratégias
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        enabled: bool = False,
    ) -> None:
        self.llm = llm_client or StubLLMClient()
        self.enabled = enabled
        self._cache: dict[str, SentimentResult] = {}

    async def analyze(
        self,
        text: str,
        source: str = "unknown",
        market_ids: Optional[list[str]] = None,
    ) -> SentimentResult:
        """
        Analisa um texto e retorna resultado de sentimento.

        Args:
            text: Texto da notícia/post.
            source: Fonte do texto.
            market_ids: IDs de mercados potencialmente afetados.
        """
        if not self.enabled:
            return SentimentResult(
                text_snippet=text[:100],
                source=source,
            )

        # Cache simples por conteúdo
        cache_key = text[:200]
        if cache_key in self._cache:
            return self._cache[cache_key]

        prompt = ANALYSIS_PROMPT_TEMPLATE.format(text=text[:2000])

        try:
            response = await self.llm.complete(prompt)
            result = self._parse_response(response, text, source, market_ids)
        except Exception as e:
            logger.warning("Erro ao analisar texto com LLM: %s", e)
            result = SentimentResult(text_snippet=text[:100], source=source)

        self._cache[cache_key] = result
        return result

    def _parse_response(
        self,
        response: str,
        text: str,
        source: str,
        market_ids: Optional[list[str]],
    ) -> SentimentResult:
        """Parseia resposta JSON do LLM."""
        import json

        try:
            # Tenta extrair JSON da resposta
            clean = response.strip()
            if "```json" in clean:
                clean = clean.split("```json")[1].split("```")[0]
            elif "```" in clean:
                clean = clean.split("```")[1].split("```")[0]

            data = json.loads(clean)

            return SentimentResult(
                text_snippet=text[:100],
                score=float(data.get("score", 0.0)),
                confidence=float(data.get("confidence", 0.0)),
                relevant_markets=market_ids or [],
                keywords=data.get("keywords", []),
                source=source,
                raw_response=data,
            )
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.debug("Falha ao parsear resposta LLM: %s", e)
            return SentimentResult(text_snippet=text[:100], source=source)

    def get_sentiment_features(
        self, market_id: str
    ) -> dict[str, float]:
        """
        Retorna features de sentimento para um mercado.

        Pode ser integrado ao FeatureEngine:
            features["llm_sentiment"] = provider.get_sentiment_features(market_id)
        """
        # Agrega sentimentos recentes para este mercado
        relevant = [
            r for r in self._cache.values()
            if market_id in r.relevant_markets and r.confidence > 0.3
        ]

        if not relevant:
            return {"sentiment_score": 0.0, "sentiment_confidence": 0.0}

        avg_score = sum(r.score for r in relevant) / len(relevant)
        avg_conf = sum(r.confidence for r in relevant) / len(relevant)

        return {
            "sentiment_score": avg_score,
            "sentiment_confidence": avg_conf,
            "sentiment_count": float(len(relevant)),
        }
