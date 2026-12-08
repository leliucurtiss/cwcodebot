from typing import Any, Tuple, List, Optional
import json
from .models import ChatMessage
from .context import message_content_to_text, detect_repetition_details
import time

class GlobalStats:
    last_tps = 0.0
    last_model = "N/A"
    last_duration = 0.0
    last_tokens = 0

global_stats = GlobalStats()

class StatsTracker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.start_time = time.perf_counter()
        self.last_print_time = self.start_time
        self.est_tokens = 0

    def update(self, text: str):
        """Call this whenever a chunk of text is received."""
        if not text: return
        # Rough estimate: 1 token ≈ 4 characters
        self.est_tokens += len(text) // 4
        
        now = time.perf_counter()
        if now - self.last_print_time >= 1.0:
            elapsed = now - self.start_time
            tps = self.est_tokens / elapsed if elapsed > 0 else 0
            # print(f"🚀 [{self.model_name}] Live TPS: {tps:.2f} | Est. Tokens: {self.est_tokens}")
            self.last_print_time = now

    def finalize(self, actual_usage: dict | None, actual_model: str = None):
        """Call this at the end of the request."""
        model_name = actual_model or self.model_name
        duration = time.perf_counter() - self.start_time

        # Use actual API usage if provided, otherwise fallback to estimate
        p_tokens = actual_usage.get("prompt_tokens", 0) if actual_usage else 0
        c_tokens = actual_usage.get("completion_tokens", 0) if actual_usage else self.est_tokens
        tps = c_tokens / duration if duration > 0 else 0

        # Update global stats for the web UI
        global_stats.last_tps = tps
        global_stats.last_model = model_name
        global_stats.last_duration = duration
        global_stats.last_tokens = p_tokens + c_tokens

        print(f"CW INFO: RESP-> {model_name:<10} Prompts: {p_tokens:>6,}; Completion: {c_tokens:>6,}; Total: {p_tokens+c_tokens:>8,}; Dur: {duration:>5.2f}s; TPS: {tps:>4.2f}")

async def prepare_chat_context(
    session_manager: Any,
    memory_manager: Any,
    storage: Any,
    context_builder: Any,
    logger: Any,
    messages: List[ChatMessage],
    project_id: Optional[str],
    conversation_id: Optional[str],
    context_files: Optional[List[str]] = None,
    knowledge_manager: Any = None,
    anchor_resolver: Any = None,
) -> Tuple[Any, Any, List[dict[str, str]]]:
    """
    Common logic to resolve session, load memory, build context, and save messages.
    Returns (session, payload_messages, original_messages).
    """
    session = session_manager.resolve(project_id, conversation_id)
    # memory = memory_manager.load(session.project, session.conversation)
    memory = []
    # stored = storage.list_messages(session.conversation.id)
    stored = []

    try:
        built = context_builder.build(
            session.project,
            memory,
            stored,
            messages,
            context_files or [],
            knowledge_manager=knowledge_manager,
            anchor_resolver=anchor_resolver,
        )
    except ValueError as e:
        logger.error(f"Context building error: {e}")
        raise

    # Circuit Breaker: Detect repetition in the built context
    is_repeated, reason = detect_repetition_details(built.messages)
    if is_repeated:
        logger.debug(f"[Circuit Breaker] Repetition detected! Reason: {reason}. Injecting warning.")
        built.messages.append({
            "role": "system", 
            "content": "Warning: You are repeating yourself. Stop performing the same action and try a different approach or summarize your findings."
        })

    for msg in messages:
        if msg.role in {"user", "assistant"}:
            content = message_content_to_text(msg.content)
            # Avoid duplicating messages already in storage
            if not any(m.role == msg.role and m.content == content for m in stored):
                storage.add_message(session.conversation.id, msg.role, content)
    
    return session, built.messages, messages

def print_messages_length(messages, label):
    total_char_size = 0
    for message in messages:
        # Include role length
        role_size = len(str(message.role))
        
        # Handle content length accurately
        content = message.content
        if isinstance(content, str):
            content_size = len(content)
        elif content is None:
            content_size = 0
        else:
            # Use json.dumps to account for JSON overhead (brackets, quotes, etc.)
            content_size = len(json.dumps(content, ensure_ascii=False, default=str))

        total_char_size += (role_size + content_size)

    # Print Total requests total character size
    # print(f"INFO:   Total {label}s: {len(messages)} with {total_char_size} chars")

