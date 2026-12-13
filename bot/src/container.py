from store import Store
from joke_generator import JokeGenerator
from famous_person_generator import FamousPersonGenerator
from general_query_generator import GeneralQueryGenerator
from gemini_client import GeminiClient
from gemma_client import GemmaClient
from grok_client import GrokClient
from codex_client import CodexClient
from claude_client import ClaudeClient
from deepseek_client import DeepSeekClient
from country_resolver import CountryResolver
from open_telemetry import Telemetry
from ai_router import AiRouter
from jev_client import JevClient
from route_selector import (
    CompositeRouteSelector,
    JevRouteSelector,
    LlmRouteSelector,
    build_route_descriptions,
)
from response_summarizer import ResponseSummarizer, is_unusable_summary
from attachment_processor import AttachmentProcessor
from fact_handler import FactHandler
from schedule_handler import ScheduleHandler
from schedule_engine import ScheduleEngine
from task_history_summarizer import TaskHistorySummarizer
from user_resolver import UserResolver
from memory_manager import MemoryManager
from language_detector import LanguageDetector
from conversation_formatter import ConversationFormatter
from config import AppConfig
from ai_client_wrappers import CompositeAIClient, RetryAIClient
from ai_client import AIClient
from wisdom_generator import WisdomGenerator
from devils_advocate_generator import DevilsAdvocateGenerator
from cobalt_client import CobaltClient
from tinyurl_client import TinyURLClient
from video_compressor import VideoCompressor
from redis_cache import RedisCache
from research_handoff import ResearchHandoffService
from request_context import RequestContextBuilder
from video_embedder import MAX_FILE_SIZE_BYTES, VideoEmbedder


class Container:
    def __init__(self, config: AppConfig | None = None):
        self.config = config or AppConfig()

        self.telemetry = Telemetry(
            service_name=self.config.otel_service_name,
            endpoint=self.config.otel_exporter_otlp_endpoint,
        )

        self.redis_cache = RedisCache(
            host=self.config.redis_host,
            port=self.config.redis_port,
            telemetry=self.telemetry,
        )

        self.cobalt_client = CobaltClient(
            base_url=self.config.cobalt_url,
            telemetry=self.telemetry,
        )

        self.tinyurl_client = TinyURLClient(
            api_token=self.config.tinyurl_api_token,
            telemetry=self.telemetry,
        )

        self.video_compressor = VideoCompressor(
            telemetry=self.telemetry,
            target_size_bytes=MAX_FILE_SIZE_BYTES,
        )

        self.video_embedder = VideoEmbedder(
            cobalt_client=self.cobalt_client,
            video_compressor=self.video_compressor,
            tinyurl_client=self.tinyurl_client,
            telemetry=self.telemetry,
        )

        self.store = Store(
            telemetry=self.telemetry,
            host=self.config.postgres_host,
            port=self.config.postgres_port,
            user=self.config.postgres_user,
            password=self.config.postgres_password,
            database=self.config.postgres_db,
            weight_coef=self.config.sample_jokes_coef,
        )

        self.gemini_flash = GeminiClient(
            api_key=self.config.gemini_api_key,
            model_name=self.config.gemini_flash_model,
            telemetry=self.telemetry,
            temperature=self.config.gemini_temperature,
            thinking_level="low",
        )

        self.gemma = self._build_gemma_client()

        self.grok = GrokClient(
            api_key=self.config.grok_api_key,
            model_name=self.config.grok_model,
            telemetry=self.telemetry,
            temperature=self.config.grok_temperature,
            reasoning_effort="low",
        )

        self.codex = CodexClient(
            telemetry=self.telemetry,
            model_name="gpt-6.3-astra",
            model_reasoning_effort="low",
        )
        self.codex_luna_offline = CodexClient(
            telemetry=self.telemetry,
            model_name="gpt-6-luna",
            model_reasoning_effort="high",
            enable_web_search=False,
        )

        self.claude = ClaudeClient(
            telemetry=self.telemetry,
            model_name="claude-opus-5-5",
            timeout_seconds=300,
        )
        self.claude_haiku_offline = ClaudeClient(
            telemetry=self.telemetry,
            model_name="claude-haiku-5-5",
            enable_web_search=False,
            timeout_seconds=60,
        )

        self.deepseek = DeepSeekClient(
            api_key=self.config.deepseek_api_key,
            model_name=self.config.deepseek_model,
            telemetry=self.telemetry,
            base_url=self.config.deepseek_base_url,
            temperature=self.config.deepseek_temperature,
            reasoning_effort="low",
        )

        self.retrying_gemma = RetryAIClient(self.gemma, telemetry=self.telemetry, max_time=60, jitter=True)
        self.retrying_grok = RetryAIClient(self.grok, telemetry=self.telemetry, max_tries=3)

        self.lightweight_fallback = CompositeAIClient(
            [
                self.claude_haiku_offline,
                self.codex_luna_offline,
                self.retrying_gemma,
                self.deepseek,
                self.retrying_grok,
            ],
            telemetry=self.telemetry,
        )

        # NOTSURE from the LLM route selector falls through to the next client; inert for other schemas.
        self.latency_critical = CompositeAIClient(
            [self.claude_haiku_offline, self.codex_luna_offline, self.deepseek, self.retrying_grok],
            telemetry=self.telemetry,
            is_bad_response=lambda r: getattr(r, "route", None) == "NOTSURE",
        )

        self.shuffled_grok_gemini = CompositeAIClient(
            [self.retrying_grok, self.gemini_flash],
            telemetry=self.telemetry,
            shuffle=True,
        )

        self.haiku_luna_deepseek_flash_fallback = CompositeAIClient(
            [self.claude_haiku_offline, self.codex_luna_offline, self.deepseek, self.gemini_flash],
            telemetry=self.telemetry,
        )

        self.claude_codex_gemini_grok = CompositeAIClient(
            [self.claude, self.codex, self.gemini_flash, self.retrying_grok],
            telemetry=self.telemetry,
        )

        self.codex_deepseek_gemini_grok = CompositeAIClient(
            [self.codex, self.deepseek, self.gemini_flash, self.retrying_grok],
            telemetry=self.telemetry,
        )

        # A summary still over the Discord limit is treated like a failure and falls through.
        self.summarizer_fallback = CompositeAIClient(
            [self.claude_haiku_offline, self.codex_luna_offline, self.codex, self.gemma, self.retrying_grok],
            telemetry=self.telemetry,
            is_bad_response=is_unusable_summary,
        )

        self.response_summarizer = ResponseSummarizer(
            self.summarizer_fallback,
            self.telemetry,
        )

        self.jev_client: JevClient | None = None
        if self.config.jev_api_key:
            self.jev_client = JevClient(
                api_key=self.config.jev_api_key,
                telemetry=self.telemetry,
                model=self.config.jev_model,
                timeout_seconds=self.config.jev_timeout_seconds,
            )

        self.language_detector = LanguageDetector(
            ai_client=self.latency_critical,
            telemetry=self.telemetry,
            jev_client=self.jev_client,
        )

        self.attachment_processor = AttachmentProcessor(
            ai_client=CompositeAIClient(
                [self.codex_luna_offline, self.retrying_gemma],
                telemetry=self.telemetry,
            ),
            telemetry=self.telemetry,
            redis_cache=self.redis_cache,
            max_file_size_mb=10,
        )

        self.user_resolver = UserResolver(self.telemetry)

        self.conversation_formatter = ConversationFormatter(self.user_resolver, self.store)

        fact_handler_client = CompositeAIClient(
            [self.codex, self.retrying_gemma, self.deepseek, self.retrying_grok],
            telemetry=self.telemetry,
        )
        self.fact_handler = FactHandler(
            ai_client=fact_handler_client,
            store=self.store,
            telemetry=self.telemetry,
        )

        self.memory_manager = MemoryManager(
            telemetry=self.telemetry,
            store=self.store,
            summary_client=self.haiku_luna_deepseek_flash_fallback,
            alias_client=self.lightweight_fallback,
            merge_client=self.lightweight_fallback,
            user_resolver=self.user_resolver,
            redis_cache=self.redis_cache,
        )

        self.joke_generator = JokeGenerator(
            joke_writer_client=self.shuffled_grok_gemini,
            joke_classifier_client=self.lightweight_fallback,
            store=self.store,
            telemetry=self.telemetry,
            language_detector=self.language_detector,
            conversation_formatter=self.conversation_formatter,
            memory_manager=self.memory_manager,
            sample_count=self.config.sample_jokes_count,
            jev_client=self.jev_client,
        )

        self.handoff_service = ResearchHandoffService(
            redis_cache=self.redis_cache,
            telemetry=self.telemetry,
        )

        self.context_builder = RequestContextBuilder(
            conversation_formatter=self.conversation_formatter,
            memory_manager=self.memory_manager,
            handoff_service=self.handoff_service,
            telemetry=self.telemetry,
        )

        self.famous_person_generator = FamousPersonGenerator(
            self.retrying_grok,
            self.response_summarizer,
            self.telemetry,
            self.conversation_formatter,
            self.context_builder,
        )

        self.general_query_generator = GeneralQueryGenerator(
            client_selector=self._build_general_ai_client,
            response_summarizer=self.response_summarizer,
            telemetry=self.telemetry,
            store=self.store,
            conversation_formatter=self.conversation_formatter,
            user_resolver=self.user_resolver,
            context_builder=self.context_builder,
        )

        self.task_history_summarizer = TaskHistorySummarizer(
            ai_client=self.haiku_luna_deepseek_flash_fallback,
            store=self.store,
            conversation_formatter=self.conversation_formatter,
            redis_cache=self.redis_cache,
            telemetry=self.telemetry,
            char_budget=self.config.schedule_history_char_budget,
        )

        self.schedule_engine = ScheduleEngine(
            store=self.store,
            telemetry=self.telemetry,
            general_query_generator=self.general_query_generator,
            handoff_service=self.handoff_service,
            task_history_summarizer=self.task_history_summarizer,
            chain_max_messages=self.config.schedule_chain_max_messages,
        )

        self.schedule_handler = ScheduleHandler(
            ai_client=self.codex_deepseek_gemini_grok,
            store=self.store,
            telemetry=self.telemetry,
            schedule_engine=self.schedule_engine,
            conversation_formatter=self.conversation_formatter,
        )

        route_descriptions = build_route_descriptions(
            self.famous_person_generator,
            self.general_query_generator,
            self.fact_handler,
            self.schedule_handler,
        )
        llm_route_selector = LlmRouteSelector(
            self.latency_critical, route_descriptions, self.user_resolver, self.telemetry
        )
        if self.jev_client is not None:
            jev_route_selector = JevRouteSelector(
                self.jev_client, route_descriptions, self.user_resolver, self.telemetry
            )
            self.route_selector = CompositeRouteSelector([jev_route_selector, llm_route_selector], self.telemetry)
        else:
            self.route_selector = llm_route_selector

        self.ai_router = AiRouter(
            self.latency_critical,
            self.telemetry,
            self.language_detector,
            self.famous_person_generator,
            self.general_query_generator,
            self.fact_handler,
            self.conversation_formatter,
            self.schedule_handler,
            self.memory_manager,
            route_selector=self.route_selector,
        )

        # Late-bound to break the engine → router → schedule_handler → engine cycle
        self.schedule_engine.ai_router = self.ai_router

        self.country_resolver = CountryResolver(self.lightweight_fallback, self.telemetry)

        self.wisdom_generator = WisdomGenerator(
            ai_client=self.shuffled_grok_gemini,
            language_detector=self.language_detector,
            conversation_formatter=self.conversation_formatter,
            response_summarizer=self.response_summarizer,
            context_builder=self.context_builder,
            telemetry=self.telemetry,
        )

        self.devils_advocate_generator = DevilsAdvocateGenerator(
            ai_client=self.claude_codex_gemini_grok,
            language_detector=self.language_detector,
            conversation_formatter=self.conversation_formatter,
            response_summarizer=self.response_summarizer,
            context_builder=self.context_builder,
            telemetry=self.telemetry,
        )

    def _build_gemma_client(self) -> AIClient:
        """Build the Gemma client, shuffling across two models when GEMMA_MODEL_2 is set.

        The two Gemma models have independent rate-limit quotas, so a shuffled composite
        doubles the effective free tier.
        """
        model_names = [self.config.gemma_model]
        if self.config.gemma_model_2:
            model_names.append(self.config.gemma_model_2)

        clients = [
            GemmaClient(
                api_key=self.config.gemma_api_key,
                model_name=model_name,
                telemetry=self.telemetry,
                temperature=self.config.gemini_temperature,
                timeout_seconds=self.config.gemma_timeout_seconds,
            )
            for model_name in model_names
        ]

        if len(clients) == 1:
            return clients[0]
        return CompositeAIClient(clients, telemetry=self.telemetry, shuffle=True)

    def _build_general_ai_client(self, preferred_backend: str) -> AIClient:
        """Create a composite client matching the fallback rules for general queries."""
        client_map: dict[str, AIClient] = {
            "gemini_flash": self.gemini_flash,
            "grok": self.retrying_grok,
            "gemma": self.retrying_gemma,
            "claude": self.claude,
            "codex": self.codex,
            "deepseek": self.deepseek,
        }

        if preferred_backend not in client_map:
            raise ValueError(f"Unknown ai_backend: {preferred_backend}")

        fallback_order = ["claude", "codex", "deepseek", "gemini_flash", "grok"]
        ordered_labels = [preferred_backend] + [label for label in fallback_order if label != preferred_backend]

        chain = [client_map[label] for label in ordered_labels]

        return CompositeAIClient(chain, telemetry=self.telemetry)


# Create a single instance to be imported by other modules
container = Container()
